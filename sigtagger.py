#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

# ===== Настройки по умолчанию =====
DEFAULT_MODEL_ID = "google/siglip-so400m-patch14-384"  # можно поменять на siglip2, если он у вас есть
PROMPT_TEMPLATES = ["{s}"]  # не синонимы, а шаблоны-обёртки
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

# ===== Утилиты =====
def detect_csv_delimiter(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as f:
        sample = f.read(2048)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=";,")
            return dialect.delimiter
        except Exception:
            return ";"

def l2_normalize(t: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return t / (t.norm(dim=-1, keepdim=True) + eps)

def safe_join_tags(tags: List[str]) -> str:
    return "_".join(tags)

def clean_filename(name: str, max_len: int = 180) -> str:
    name = name.strip().replace(" ", "_")
    name = re.sub(r"[^0-9A-Za-zА-Яа-яЁё_\.\-]", "", name)
    if len(name) > max_len:
        name = name[:max_len]
    return name or "untitled"

def ensure_unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    i = 2
    while True:
        candidate = path.with_name(f"{stem}({i}){suffix}")
        if not candidate.exists():
            return candidate
        i += 1

def hash_for_cache(tags_csv: Path, model_id: str, templates: List[str]) -> str:
    h = hashlib.sha256()
    h.update(model_id.encode("utf-8"))
    h.update("\n".join(templates).encode("utf-8"))
    h.update(tags_csv.read_bytes())
    return h.hexdigest()

# ===== Структуры =====
@dataclass
class TagItem:
    tag: str
    surfaces: List[str]
    prompt_indices: List[int]

@dataclass
class TextBank:
    prompts: List[str]
    prompt_to_tag_idx: List[int]
    embeds: torch.Tensor

# ===== Загрузка тегов =====
def load_tags(tags_csv: Path) -> List[TagItem]:
    delimiter = detect_csv_delimiter(tags_csv)
    items: List[TagItem] = []
    with tags_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if "tag" not in reader.fieldnames:
            raise ValueError(f"В {tags_csv} не найдена колонка 'tag'")
        for row in reader:
            raw_tag = (row.get("tag") or "").strip()
            if raw_tag:
                items.append(TagItem(tag=raw_tag, surfaces=[raw_tag], prompt_indices=[]))
    if not items:
        raise ValueError("Пустой словарь тегов (файл tags.csv).")
    return items

# ===== Модель SigLIP: гибкая загрузка (новые/старые transformers) =====
def load_siglip_modules(model_id: str, device: torch.device):
    try:
        from transformers import (
            SiglipTextModelWithProjection,
            SiglipVisionModelWithProjection,
        )
        text_model = SiglipTextModelWithProjection.from_pretrained(model_id).to(device).eval()
        vision_model = SiglipVisionModelWithProjection.from_pretrained(model_id).to(device).eval()
        for m in (text_model, vision_model):
            for p in m.parameters():
                p.requires_grad_(False)
        return {"mode": "split", "text": text_model, "vision": vision_model}
    except Exception:
        from transformers import SiglipModel
        model = SiglipModel.from_pretrained(model_id).to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return {"mode": "mono", "model": model}

# ===== Текстовые промпты и кэш =====
def build_text_prompts(tags: List[TagItem], templates: List[str]) -> Tuple[List[str], List[int]]:
    prompts: List[str] = []
    owners: List[int] = []
    for idx, item in enumerate(tags):
        for s in item.surfaces:
            for tpl in templates:
                prompts.append(tpl.format(s=s))
                owners.append(idx)
    return prompts, owners

def encode_texts(processor, ctx, texts: List[str], device: torch.device, batch_size: int = 64) -> torch.Tensor:
    all_vecs = []
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Encoding tags (text)", unit="batch"):
            batch = texts[i:i+batch_size]
            enc = processor(text=batch, padding=True, truncation=True, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            if ctx["mode"] == "split":
                out = ctx["text"](**enc)
                vec = out.text_embeds
            else:
                vec = ctx["model"].get_text_features(**enc)
            vec = l2_normalize(vec)
            all_vecs.append(vec.cpu())
    return torch.cat(all_vecs, dim=0)

def load_or_build_textbank(tags_csv: Path, model_id: str, processor, ctx,
                           tags: List[TagItem], device: torch.device,
                           cache_dir: Path, batch_size: int) -> TextBank:
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hash_for_cache(tags_csv, model_id, PROMPT_TEMPLATES)
    meta_path = cache_dir / f"tags_{h}.meta.json"
    emb_path = cache_dir / f"tags_{h}.emb.pt"

    if meta_path.exists() and emb_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        embeds = torch.load(emb_path, map_location="cpu")
        prompts = meta["prompts"]
        owners = meta["owners"]
        for p_idx, tag_idx in enumerate(owners):
            tags[tag_idx].prompt_indices.append(p_idx)
        return TextBank(prompts=prompts, prompt_to_tag_idx=owners, embeds=embeds)

    prompts, owners = build_text_prompts(tags, PROMPT_TEMPLATES)
    embeds = encode_texts(processor, ctx, prompts, device, batch_size=batch_size)

    meta = {"prompts": prompts, "owners": owners}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save(embeds, emb_path)

    for p_idx, tag_idx in enumerate(owners):
        tags[tag_idx].prompt_indices.append(p_idx)

    return TextBank(prompts=prompts, prompt_to_tag_idx=owners, embeds=embeds)

# ===== Кодирование изображения =====
def encode_image(processor, ctx, image_path: Path, device: torch.device) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    enc = processor(images=img, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        if ctx["mode"] == "split":
            out = ctx["vision"](**enc)
            vec = out.image_embeds
        else:
            vec = ctx["model"].get_image_features(**enc)
        vec = l2_normalize(vec)
    return vec.cpu().squeeze(0)

# ===== Ранжирование тегов =====
def rank_tags_for_image(img_vec: torch.Tensor, textbank: TextBank, tags: List[TagItem],
                        topk: int, threshold: float) -> Tuple[List[str], List[float]]:
    sims = (textbank.embeds @ img_vec)
    tag_scores: List[float] = []
    for item in tags:
        if not item.prompt_indices:
            tag_scores.append(-1.0)
            continue
        idxs = torch.tensor(item.prompt_indices, dtype=torch.long)
        best = float(torch.max(sims[idxs]).item())
        tag_scores.append(best)

    order = sorted(range(len(tags)), key=lambda i: tag_scores[i], reverse=True)

    chosen, chosen_scores = [], []
    for i in order:
        sc = tag_scores[i]
        if len(chosen) < topk:
            # минимально 1 тег, остальные — по порогу
            if sc >= threshold or len(chosen) == 0:
                chosen.append(tags[i].tag)
                chosen_scores.append(sc)
        else:
            break
    return chosen, chosen_scores

# ===== Сканирование папки =====
def gather_images(dir_path: Path) -> List[Path]:
    files = []
    for p in sorted(dir_path.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            files.append(p)
    return files

# ===== CLI =====
def main():
    ap = argparse.ArgumentParser(description="Semantically tag images with your tag list using SigLIP/SigLIP-2.")
    ap.add_argument("--images", type=str, required=True, help="Папка с изображениями")
    ap.add_argument("--tags", type=str, required=True, help="CSV со словарём тегов ('tag' колонка)")
    ap.add_argument("--output", type=str, default="./output", help="Куда сохранить mapping.csv")
    ap.add_argument("--cache", type=str, default="./cache", help="Кэш эмбеддингов тегов")
    ap.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="HF модель (напр. google/siglip-so400m-patch14-384)")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Устройство")
    ap.add_argument("--topk", type=int, default=3, help="Сколько тегов писать в имя")
    ap.add_argument("--threshold", type=float, default=0.30, help="Порог похожести (>=0.0). Поставь 0.0, чтобы всегда добивать до topk")
    # РЕЖИМ ПО УМОЛЧАНИЮ — ПЕРЕИМЕНОВАНИЕ:
    ap.add_argument("--mode", type=str, default="rename", choices=["none", "txt", "rename"],
                    help="none — только mapping.csv; txt — *.tags.txt рядом; rename — переименовать файлы (по умолчанию)")
    ap.add_argument("--max-filename-len", type=int, default=180, help="Ограничение длины имени при rename")
    ap.add_argument("--batch-text", type=int, default=64, help="Batch для текстовых эмбеддингов")
    args = ap.parse_args()

    images_dir = Path(args.images)
    tags_csv = Path(args.tags)
    out_dir = Path(args.output)
    cache_dir = Path(args.cache)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            print("⚠️  CUDA недоступна, переключаюсь на CPU.", file=sys.stderr)
    else:
        device = torch.device("cpu")

    # 1) Теги
    tags = load_tags(tags_csv)

    # 2) Процессор и модель
    processor = AutoProcessor.from_pretrained(args.model_id, use_fast=True)
    ctx = load_siglip_modules(args.model_id, device)

    # 3) Текстовый кэш
    textbank = load_or_build_textbank(tags_csv, args.model_id, processor, ctx, tags, device, cache_dir, args.batch_text)

    # 4) Картинки
    img_files = gather_images(images_dir)
    if not img_files:
        print("В папке изображений ничего не найдено.", file=sys.stderr)
        sys.exit(1)

    # 5) Обработка
    mapping_rows = [("old_name", "new_name", "tags", "scores")]
    for img_path in tqdm(img_files, desc="Tagging & renaming images", unit="img"):
        img_vec = encode_image(processor, ctx, img_path, device)
        chosen_tags, chosen_scores = rank_tags_for_image(
            img_vec, textbank, tags, topk=args.topk, threshold=args.threshold
        )

        base = clean_filename(safe_join_tags(chosen_tags) if chosen_tags else "untitled",
                              max_len=args.max_filename_len)
        new_name = f"{base}{img_path.suffix.lower()}"

        # Вывод
        if args.mode == "txt":
            sidecar = img_path.with_suffix(img_path.suffix + ".tags.txt")
            sidecar.write_text(safe_join_tags(chosen_tags), encoding="utf-8")
        elif args.mode == "rename":
            final_path = ensure_unique_path(img_path.with_name(new_name))
            if final_path != img_path:
                img_path.rename(final_path)
                new_name = final_path.name

        mapping_rows.append((
            img_path.name,
            new_name,
            "|".join(chosen_tags),
            "|".join(f"{s:.4f}" for s in chosen_scores),
        ))

    # 6) mapping.csv
    mapping_csv = out_dir / "mapping.csv"
    with mapping_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(mapping_rows)

    print(f"✅ Готово. Отчёт: {mapping_csv}")
    if args.mode == "txt":
        print("ℹ️  Рядом с изображениями созданы *.tags.txt")
    if args.mode == "rename":
        print("ℹ️  Файлы в папке images переименованы в формат 'Тег1_Тег2_Тег3<ext>' (top-3). "
              "Чтобы всегда было ровно 3 — запускай с --threshold 0.0")

if __name__ == "__main__":
    main()
