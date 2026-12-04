# Titanic — воспроизводимая лабораторная с DVC

Задача работы — предсказать, выжил ли пассажир «Титаника», и сравнить наборы признаков и модели. DVC разделяет работу на три этапа: подготовку данных, обучение модели и оценку на отложенной выборке.

## Что было сделано

1. Исходный набор Kaggle Titanic (`raw.csv`, 891 пассажир) добавлен под контроль DVC. Его хеш хранится в [`data/raw.csv.dvc`](data/raw.csv.dvc).
2. В [`preprocess.py`](preprocess.py) создаются подготовленные `data/train.csv` и `data/test.csv`.
3. В [`train.py`](train.py) выбранная модель обучается на `data/train.csv` и сохраняется в `model/model.joblib`.
4. В [`evaluation.py`](evaluation.py) сохранённая модель проверяется на `data/test.csv`, а результаты записываются в `evaluation/`. [`dvc.lock`](dvc.lock) фиксирует состояние всех этапов.
5. В экспериментах `baseline` и `extended` сравниваются базовые и расширенные признаки. Дополнительно в проекте есть отдельные запуски Ludwig и LightAutoML.

## Результаты

В таблице приведены исторические результаты первой версии проекта, усреднённые по пяти фолдам на полном наборе. Результаты текущего пайплайна на отложенном `data/test.csv` приведены в разделе LightAutoML.

| Эксперимент | Accuracy | F1 по выжившим | ROC-AUC |
| --- | ---: | ---: | ---: |
| `baseline` | 83,39% | 75,86% | 0,87245 |
| `extended` | 83,95% | 78,10% | 0,87283 |

Расширенный набор дал **+0,56 п. п. Accuracy и +2,24 п. п. F1**. При этом ROC-AUC почти не изменился. При стандартном выборе класса модель нашла на 23 выживших больше (`233 → 256`), но добавила 18 ложных предсказаний выживания (`39 → 57`). По графику важности, перемешивание `Sex` снижало Accuracy расширенной модели примерно на 10,01 п. п., а перемешивание `Title` — на 5,16 п. п.

## Как запустить в Windows

Понадобятся Git, Python 3.13 и DVC. Откройте корень репозитория в VS Code и запустите PowerShell. При первой установке зависимостей выполните:

```powershell
py -3.13 -m pip install -r requirements.txt
dvc version
```

Первая команда устанавливает версии библиотек, указанные в [`requirements.txt`](requirements.txt). Вторая проверяет, что `dvc` доступен в терминале. Этапы запускают `preprocess.py`, `train.py` и `evaluation.py`, поэтому пакеты должны быть доступны именно этому Python.

Скопируйте исходный `train.csv` из соревнования Titanic в `data/raw.csv`. Нужен файл с целевым столбцом `Survived`. В репозитории хранится `data/raw.csv.dvc` с метаданными, а исходный CSV игнорируется Git. В текущей конфигурации отдельное DVC-хранилище не настроено. [Данные Titanic на Kaggle](https://www.kaggle.com/competitions/titanic/data)

```powershell
dvc repro
Get-Content .\evaluation\metrics.json
```

`dvc repro` проверяет входы, настройки и выходы. Он запускает устаревшие этапы в порядке `preprocess → train → evaluation`. `Get-Content` показывает итоговые метрики. Для принудительного повторного запуска используйте `dvc repro --force`.

## Как переключаться между Python-окружениями

В Windows основной DVC-пайплайн и установленный Ludwig используют Python 3.13. Для LightAutoML создано отдельное окружение `.venv-lightautoml` на Python 3.11. Все команды ниже выполняются в PowerShell из корня проекта.

### Способ 1. Вызывать нужный Python напрямую

Активация окружения при таком запуске не нужна. Например, из нового терминала можно последовательно запустить Ludwig, LightAutoML и основной пайплайн:

```powershell
ludwig train --config ludwig_titanic.yaml --dataset data/train.csv --output_directory ludwig_results --skip_save_progress --skip_save_model
.\.venv-lightautoml\Scripts\python.exe .\train_lightautoml.py
dvc repro
```

Команда `ludwig` использует CLI, установленный в Python 3.13. Проверьте его путь через `Get-Command ludwig`, если в системе несколько установок. Для LightAutoML путь к интерпретатору указан прямо в команде. DVC выбирает Python для своих этапов по `cmd` в `dvc.yaml`, где используется `py -3.13`. При запуске других скриптов на основном Python можно явно указать версию, например `py -3.13 .\train.py`.

### Способ 2. Активировать окружение в терминале

Если предстоит выполнить несколько команд LightAutoML подряд, активируйте окружение:

```powershell
.\.venv-lightautoml\Scripts\Activate.ps1
python --version
python -c "import sys; print(sys.executable)"
python .\train_lightautoml.py
deactivate
```

В активном окружении команда `python` указывает на `.venv-lightautoml\Scripts\python.exe` и показывает Python 3.11. `deactivate` возвращает терминал к прежним настройкам. Затем можно запускать Ludwig или активировать другое окружение. Если PowerShell блокирует `Activate.ps1`, используйте первый способ с прямым путём к `python.exe`.

Для ещё одного инструмента создайте отдельное окружение на подходящей версии Python. Например, эти команды создают окружение на Python 3.13, проверяют его и выходят из него:

```powershell
py -3.13 -m venv .venv-other
.\.venv-other\Scripts\Activate.ps1
python -m pip --version
deactivate
```

Устанавливайте зависимости через `python -m pip` внутри нужного окружения или указывайте полный путь к его `python.exe`. Так пакеты попадут туда же, откуда будет запускаться инструмент.

## Как повторить сравнение

Из корня репозитория запустите эксперименты с именами, которые ещё не заняты в вашей копии:

```powershell
dvc exp run -n baseline -S 'model=forest' -S 'features=baseline'
dvc exp run -n extended -S 'model=forest' -S 'features=extended'
dvc exp show
```

Первые две команды обучат модель с разными наборами признаков и сохранят результаты под именами `baseline` и `extended`. `dvc exp show` откроет таблицу параметров и метрик. После запуска `extended` в рабочей папке будут его результаты. Если эти эксперименты уже видны в таблице, можно сразу перейти к просмотру графиков.

В **VS Code** установите [DVC by lakeFS](https://marketplace.visualstudio.com/items?itemName=lakeFS.lakefs-dvc). Через `Ctrl+Shift+P` откройте `DVC: Show Experiments`, отметьте оба эксперимента в таблице и выполните `DVC: Show Plots`. Сравните ROC-кривые, матрицы ошибок и важность признаков. [Сравнение экспериментов в DVC](https://doc.dvc.org/user-guide/experiment-management/comparing-experiments#compare-plots)

Из **PowerShell** то же сравнение можно открыть в браузере:

```powershell
dvc plots diff baseline extended --out .dvc/tmp/titanic-plots
Invoke-Item .\.dvc\tmp\titanic-plots\index.html
```

Для графиков только по текущей папке используйте `dvc plots show --out .dvc/tmp/titanic-plots`. Обычный `git push` публикует коммиты ветки. Эксперименты DVC хранятся локально, пока их не отправят отдельно, поэтому в новом клоне их можно повторить командами выше.

## Сравнение моделей на расширенных признаках

В таблице показаны исторические результаты кросс-валидации до перехода на отложенный тестовый набор.

| Эксперимент | Accuracy | F1 по выжившим | ROC-AUC |
| --- | ---: | ---: | ---: |
| `model-forest` | 83,95% | 78,10% | 0,87283 |
| `model-logistic` | 82,94% | 77,45% | 0,87292 |
| `model-tree` | 83,16% | 77,22% | 0,86743 |

Случайный лес показал лучшие Accuracy и F1. Логистическая регрессия нашла на 6 выживших больше (`262` против `256`), и при этом дала на 15 больше ложных прогнозов выживания (`72` против `57`). ROC-AUC леса и регрессии отличается менее чем на `0,0001`.

Команды ниже проверяют все три модели на одном отложенном наборе. В `params.yaml` параметр `model` выбирает `forest` (случайный лес), `logistic` (логистическую регрессию) или `tree` (дерево решений). Эксперименты используют временные каталоги. Если `data/raw.csv` только что скопирован в свежий клон, сначала добавьте его в кэш командой `dvc add data/raw.csv`.

```powershell
dvc exp run --temp -n model-forest -S 'model=forest' -S 'features=extended'
dvc exp run --temp -n model-logistic -S 'model=logistic' -S 'features=extended'
dvc exp run --temp -n model-tree -S 'model=tree' -S 'features=extended'
dvc plots diff model-forest model-logistic model-tree --out .dvc/tmp/titanic-model-plots
```

Выберите эти три эксперимента в VS Code или откройте `.dvc/tmp/titanic-model-plots/index.html` в браузере.

## Отдельный эксперимент с Ludwig

Ludwig обучает табличную модель, которая предсказывает `Survived`. В [`ludwig_titanic.yaml`](ludwig_titanic.yaml) описаны входные признаки, бинарная цель и настройки обучения: до 10 эпох, размер пакета 64. Эксперимент запускается отдельно от основного DVC-пайплайна.

В PowerShell из корня проекта установите проверенную версию и запустите эксперимент:

```powershell
py -3.13 -m pip install ludwig==0.17.10
dvc repro preprocess
ludwig train --config ludwig_titanic.yaml --dataset data/train.csv --output_directory ludwig_results --skip_save_progress --skip_save_model
```

`dvc repro preprocess` готовит `data/train.csv` из `data/raw.csv`. Если исходного файла ещё нет, положите размеченный `train.csv` из Kaggle в `data/raw.csv`. Ludwig делит подготовленный `data/train.csv` на собственные обучающую, валидационную и тестовую части. Для прямого сравнения с моделями основного пайплайна обе модели нужно оценить на одном и том же `data/test.csv`.

Флаги `--skip_save_progress` и `--skip_save_model` обходят ошибки Windows, которые возникали при сохранении чекпоинтов и весов. Этот запуск сохраняет статистику обучения без весов модели и возможности продолжить обучение с чекпоинта.

```powershell
Get-Content .\ludwig_results\experiment_run\training_statistics.json
```

Так можно открыть статистику первого запуска. При повторных запусках проверьте путь, который Ludwig напечатает в терминале. Папка `ludwig_results/` исключена из Git.

## Отдельный эксперимент с LightAutoML

[`train_lightautoml.py`](train_lightautoml.py) обучает `TabularAutoML` на расширенных признаках из `data/train.csv` и проверяет прогнозы на `data/test.csv`. Запуск выполняется напрямую через Python. Для скрипта используется Python **3.11 x64** и отдельное окружение `.venv-lightautoml`. У зависимости `statsmodels==0.14.0` есть готовый пакет для Windows под Python 3.11. [Пакеты statsmodels на PyPI](https://pypi.org/project/statsmodels/0.14.0/#files)

Первый запуск из корня проекта в PowerShell:

```powershell
py -3.11 -m venv .venv-lightautoml
.\.venv-lightautoml\Scripts\python.exe -m pip install --only-binary=statsmodels "numpy<2" "lightautoml==0.4.2"
dvc repro preprocess
.\.venv-lightautoml\Scripts\python.exe .\train_lightautoml.py
```

Если окружение уже настроено и данные подготовлены, достаточно последней команды. После запуска в `evaluation_lightautoml/` появятся `metrics.json` и `predictions.csv`. Каждый новый запуск перезаписывает эти файлы. Папки окружения и результатов исключены из Git.

| Модель на тех же 179 пассажирах `data/test.csv` | Accuracy | F1 по выжившим | ROC-AUC |
| --- | ---: | ---: | ---: |
| Случайный лес (`forest`, `extended`) | 80,45% | 73,28% | 0,8468 |
| LightAutoML (`extended`) | 83,24% | 77,94% | 0,8567 |

В этом запуске LightAutoML улучшил Accuracy на 2,79 п. п. и F1 на 4,66 п. п. Подбор моделей и параметров ограничен временем, поэтому при повторе метрики могут немного отличаться. [Как работает скрипт LightAutoML](PROJECT_GUIDE.md#как-работает-train_lightautomlpy)
