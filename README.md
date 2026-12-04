# Titanic — воспроизводимая лабораторная с DVC

Задача работы — предсказать, выжил ли пассажир «Титаника», и сравнить наборы признаков и модели. DVC разделяет работу на три этапа: подготовку данных, обучение модели и оценку на отложенной выборке.

## Что было сделано

1. Исходный набор Kaggle Titanic (`raw.csv`, 891 пассажир) добавлен под контроль DVC. Его хеш хранится в [`data/raw.csv.dvc`](data/raw.csv.dvc).
2. В [`preprocess.py`](preprocess.py) создаются подготовленные `data/train.csv` и `data/test.csv`.
3. В [`train.py`](train.py) выбранная модель обучается на `data/train.csv` и сохраняется в `model/model.joblib`.
4. В [`evaluation.py`](evaluation.py) сохранённая модель проверяется на `data/test.csv`, а результаты записываются в `evaluation/`. [`dvc.lock`](dvc.lock) фиксирует состояние всех этапов.
4. Выполнены два эксперимента. `baseline` использует базовые признаки. `extended` добавляет обращение из имени, семейные, возрастные признаки и признаки каюты. В обоих вариантах возраст заполняется медианой, а параметры леса и проверочные фолды одинаковы.

## Результаты

Метрики в таблице получены на отложенных строках `data/test.csv`, которые не использовались при обучении.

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

Поместите исходный `train.csv` из [соревнования Titanic на Kaggle](https://www.kaggle.com/competitions/titanic/data) в папку `data`. Нужен файл с целевым столбцом `Survived`. В репозитории публикуется `.dvc`-файл с метаданными, а исходный CSV добавлен в `data/.gitignore`. В текущей конфигурации отдельное DVC-хранилище не настроено.

```powershell
dvc repro
Get-Content .\evaluation\metrics.json
```

`dvc repro` проверяет входы, настройки и выходы. Он запускает устаревшие этапы в порядке `preprocess → train → evaluation`. `Get-Content` показывает итоговые метрики. Для принудительного повторного запуска используйте `dvc repro --force`.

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

| Эксперимент | Accuracy | F1 по выжившим | ROC-AUC |
| --- | ---: | ---: | ---: |
| `model-forest` | 83,95% | 78,10% | 0,87283 |
| `model-logistic` | 82,94% | 77,45% | 0,87292 |
| `model-tree` | 83,16% | 77,22% | 0,86743 |

Случайный лес показал лучшие Accuracy и F1. Логистическая регрессия нашла на 6 выживших больше (`262` против `256`), и при этом дала на 15 больше ложных прогнозов выживания (`72` против `57`). ROC-AUC леса и регрессии отличается менее чем на `0,0001`.

Для всех трёх моделей используются одинаковые фолды и предобработка. В `params.yaml` параметр `model` выбирает `forest` (случайный лес), `logistic` (логистическую регрессию) или `tree` (дерево решений). Команды сравнения используют временные каталоги. Если `train.csv` только что скопирован в свежий клон, сначала добавьте его в кэш командой `dvc add data/train.csv`.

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
