# sigtagger — семантическое переименование изображений по списку тегов

`sigtagger` — небольшой офлайн‑скрипт на SigLIP(-2), который берёт папку с изображениями и **ваш список тегов**, находит для каждого изображения наиболее подходящие теги и **переименовывает файл** в формате `Тег1_Тег2_...<ext>`.

* Работает локально (CPU/GPU), без интернета после первого скачивания модели.
* Поддерживает список тегов в **CSV** (`tag` — единственная колонка) **или TXT** (по одному тегу в строке).
* Выдаёт отчёт `output/mapping.csv`, опционально создаёт `*.tags.txt` рядом с картинками.

---

## Требования

* Python 3.10+ (рекомендовано 3.11/3.12)
* `torch`, `transformers`, `Pillow`, `tqdm`, `python‑slugify`

> Модель по умолчанию: `google/siglip-so400m-patch14-384`. Можно переопределить через `--model-id`.

---

## Установка (через Git)

```bash
# Клонировать репозиторий
git clone https://github.com/UsmanSakhbeev/images-classification
cd sigtagger

# Создать и активировать виртуальное окружение (Linux/macOS)
python -m venv .venv
source .venv/bin/activate

# Для Windows PowerShell
# py -m venv .venv
# .\.venv\Scripts\Activate.ps1

# Установить зависимости
pip install -U "torch>=2.1.0" "transformers>=4.44.0" "tqdm>=4.66.0" "Pillow>=10.0.0" "python-slugify>=8.0.0"
```

Положите изображения в папку `images/` и список тегов в `tags.csv` или `tags.txt` в корне проекта.

**Пример `tags.csv`**

```csv
tag
кот
диван
рыцарь
маг
джунгли
```

**Пример `tags.txt`**

```
кот
диван
рыцарь
маг
джунгли
```

---

## Запуск (два варианта)

### Вариант A — CPU (универсально)

```bash
python sigtagger.py \
  --images ./images \
  --tags ./tags.csv \
  --topk 8 \
  --threshold 0.0 \
  --mode rename \
  --device cpu
```

### Вариант B — CUDA (если есть GPU)

```bash
# (Опционально) поставить PyTorch с нужной версией CUDA — см. инструкции на pytorch.org
# пример для CUDA 12.1 на Windows:
# pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio

python sigtagger.py \
  --images ./images \
  --tags ./tags.csv \
  --topk 8 \
  --threshold 0.0 \
  --mode rename \
  --device cuda
```

> `--topk 8` — максимум тегов в имени (до 8).
> `--threshold 0.0` — «добиваем» до `topk`, даже если уверенность низкая.
> `--mode rename` — переименовывать файлы; есть также `--mode txt` и `--mode none`.

---

## Поведение и результаты

* Переименование происходит **прямо в `images/`**. Конфликты имён решаются добавлением суффиксов `(2)`, `(3)` и т.д.
* Всегда пишется отчёт `output/mapping.csv` с колонками: `old_name,new_name,tags,scores`.
* Для стабильности русских тегов можно в коде оставить только русскую обёртку: вверху `sigtagger.py` изменить

  ```python
  PROMPT_TEMPLATES = ["{s}"]  # вместо ["{s}", "a photo of {s}"]
  ```

  Кэш эмбеддингов тегов пересчитается автоматически.

---

## Частые вопросы

* **TXT вместо CSV?** Да: `--tags tags.txt` (по одному тегу в строке).
* **Где хранится кэш модели?** По умолчанию — в кэше `transformers`. Можно переопределить:

  ```bash
  export HF_HOME="/path/to/hf_cache"
  export TRANSFORMERS_CACHE="$HF_HOME/transformers"
  export TORCH_HOME="/path/to/torch_cache"
  ```

  (В Windows PowerShell: `$env:HF_HOME = "D:\hf_cache"` и т.д.)
* **Модель другая?** Поменяйте `--model-id`, например: `google/siglip2-so400m-patch14-384`.

---

## Мини‑подсказки качества

* Держите теги в одном языке (лучше RU, если картинки и термины русские).
* Для узких доменов держите теги конкретными (без синонимов).
* Если теги слишком длинные — ограничьте имя: `--max-filename-len 120`.

---

## Лицензия и ответственность

Этот проект предназначен как утилита для локальной обработки изображений. Убедитесь, что используете модель и веса в соответствии с их лицензиями и что у вас есть права на обработку изображений.
