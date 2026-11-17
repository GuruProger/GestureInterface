# Анализ литературы и практических источников: распознавание жестов для управления устройствами

**Проект:** GestureInterface (Python 3.14, MediaPipe 1.2.x, OpenCV 5.0, CPU, одна рука, веб-камера 640×480)
**Дата:** 2026-11-17
**Цель документа:** обосновать архитектуру v1 (статические жесты + свайпы, событийный движок, сервис + SDK, демо) и определить, как измерить и подтвердить точность ≥80%.

---

## 0. Метод и уровни доказательности

Источники собраны тремя независимыми исследованиями: академические публикации, инженерная документация MediaPipe и open-source репозитории. Для каждого утверждения указан уровень:

- **[ОФ]** — официальная документация, model card, release notes, PyPI-метаданные;
- **[РЕЦ]** — рецензируемая статья или официальный preprint авторов модели;
- **[ПРЕП]** — препринт без рецензирования;
- **[ТРЕТ]** — сторонний бенчмарк, блог, StackOverflow, код сообщества;
- **[КОД]** — прочитанный исходный код репозитория.

Числа из источников приводятся как заявленные авторами. Где доступен только abstract/snippet, это помечено. Ни один источник не проверялся на нашем железе — локальные измерения обязательны.

---

## 1. Резюме: что это значит для проекта

1. **Признаковое пространство выбрано верно.** 21 landmark (63 нормализованных координаты) — то же представление, что в сильнейших сопоставимых работах. Нормализация относительно запястья даёт **+3–4 п.п.** к точности по сравнению с сырыми координатами (Gil-Martín 2025: 80.56% → 84.66%). Даже 4–6 landmark'ов сохраняют ≥81%, то есть информация в признаках есть, вопрос в модели и протоколе.
2. **Статические жесты можно закрыть canned-классификатором MediaPipe**, но его опубликованные метрики — не наша точность: model card даёт fairness SS-F1 95.5%/93.9%, а официальная статья — **87.9% mean recall на 6 жестах при 1% FPR на выборке всего из 18 пользователей**. Собственное измерение обязательно.
3. **Свайпы обоснованно делать правилами, а не DTW/HMM/LSTM.** Для маленького геометрически определённого набора жестовая правило может быть точным: Thakur 2026 — **95% detection, 0 FP на 240 near-miss, 6.7 мс** временной ошибки, без обучения. Обученные temporal-модели требуют ~50 тыс. клипов, чтобы выиграть 7–12 п.п. на 15 классах (Wang 2026); DTW-HMM измеримо слабее (Fan 2024).
4. **Наши параметры свайпа консервативны.** Наблюдённый диапазон в коде: 0.06–0.15 нормализованной ширины, окно 400–500 мс, кулдаун 500–1000 мс. Наши 0.18 / 400 мс / 600 мс уменьшат ложные срабатывания, но потребуют более решительного жеста. Стоит добавить три защиты от двойного срабатывания, доминирование оси и, возможно, нормировку на размер руки.
5. **Точность ≥80% должна измеряться на уровне событий/клипов, с разбиением по субъектам/сессиям и доверительным интервалом.** Frame-level random split завышает результат (Varga 2026: >99% — артефакт утечки). Для ±5 п.п. нужно ~250 независимых клипов; чтобы с 95% уверенностью утверждать, что истинная точность >80%, наблюдённая должна быть ~85% при n≥250.
6. **Цель по задержке — 30 FPS.** Официальная латентность GestureRecognizer на Pixel 6 CPU — **16.76 мс/кадр**, это уже половина бюджета 60 FPS. Для 30 FPS бюджет 33.3 мс; локально нужно измерить p50/p95/p99 по стадиям. Транспорт при частоте событий 1–5 Гц даёт <1 мс — оптимизировать IPC раньше времени не нужно.
7. **Противоречие в документации по зеркалированию обязательно проверить физически.** Текущие task-гайды говорят, что зеркальное изображение инвертирует handedness; legacy Hands doc утверждает обратное. Не хардкодить flip до теста.
8. **Лицензии:** безопасно переиспользовать Kazuhito00, kinivi, GesturePresenter, RylanBot, WaveBeats (MIT/Apache-2.0). ai-forever, Basasai, naufal, conductor — только изучать до подтверждения лицензии; Viral-Doshi, вероятно, GPLv3.

---

## 2. Академическая литература

### 2.1. Статическая классификация по 21 landmark'у

| Исследование | Метод и данные | Точность (как заявлено) | Оговорка |
|---|---|---|---|
| **Gil-Martín et al., 2025** (ICAART, DOI 10.5220/0013053500003890) | IPN Hand: 50 субъектов, 13 классов; Subject-Wise CV; RNN на 125 шагах | Сырые landmarks **80.56 ± 1.19%**; антропометрия **82.20 ± 1.15%**; скорость **72.93 ± 1.34%**; wrist-relative по кадрам **83.67 ± 1.12%**; wrist по первому кадру **84.66 ± 1.09%**; 6 landmark'ов **82.15%**; 4 — **81.46%** | Полный abstract; протокол независимых пользователей — сильная сторона |
| **Mahmood et al., 2024** (Springer, DOI 10.1007/978-3-031-59707-7_23) | MediaPipe + SVM, собственные веб-камерные изображения; 10 классов, 2 000 изображений | **97.8%** | Только abstract; протокол разбиения не указан — верхняя граница, не план |
| **Kumar et al., 2023** (arXiv 2305.05296) | MediaPipe + CNN, ASL-алфавит | **99.95%** | Только abstract; нет размеров выборки и split — читать как предупреждение об утечке |
| **Wang et al., 2026** (Sensors 26(5):1558) | MediaPipe 21 3D, wrist-normalized; joint-angle пороги + majority vote N=3 | Статика до **96%**; landmark-only baseline на Jester (15 классов) — **78%** | Полный текст; несогласованность Jetson Nano / Orin Nano Super в разделе железа |
| **Aiman & Ahmad, 2024** (CAVW 35(1):e2207) | GCN на углах/расстояниях скелета | DHG-14/28: **90% / 88%**; SHREC: **94.05% / 89.4%** | Abstract/snippet, издатель 403; протокол не проверен |
| **Tatlı & Abbaszadi, 2026** (Research Square, препринт) | MediaPipe + SVM baseline при смене фона/освещения | **59.2% accuracy, 58.0% macro F1** | Препринт, snippet; контрапункт к 97–99% |

**Вывод.** ≥80% на 21 landmark'е достижимо малой моделью (SVM/MLP/RNN), но разброс 59–99% объясняется не методом, а протоколом и качеством детекции. Для 7 статических классов нет смысла обучать новую модель в v1: canned-классификатор MediaPipe уже решает задачу, а наш вклад — событийная логика и честное измерение. Если понадобится custom-класс, отправная точка — SVM/MLP на wrist-normalized landmarks, а не GCN/CNN.

### 2.2. Динамические жесты: правила против DTW/HMM/LSTM

**Wang et al., 2026** — редкое прямое сравнение методов на одном протоколе (Jester, 15 классов, 50 420 клипов, split 80/20):

| Метод | Точность |
|---|---|
| 3DCNN-LSTM | 71% |
| **MediaPipe-only (landmark baseline)** | **78%** |
| CNN-BiLSTM | 85.39% |
| MobileNetV2-LSTM | 84% |
| CNN-DBW | 89.33% |
| MediaPipe-CNN-LSTM | 89.25% |
| CNN-LSTM-DSA (предложенный) | **90.19%** (81 мс, 2.85 МБ, 656 параметров) |

Обученная temporal-модель выигрывает у landmark-only ~7–12 п.п., но требует десятков тысяч клипов и даёт 81 мс на Jetson. Для четырёх осевых свайпов это несоразмерно.

**Thakur, 2026** (arXiv 2609.13269, training-free) — правило на знаке нормализованного 2D cross product рёбер ладони (landmarks 0, 5, 17) для детекции переворота кисти:

- **95% detection rate**, **0 false positives на 240 near-miss последовательностях**;
- средняя ошибка временной локализации **6.7 мс** (против 23.0 мс с округлением);
- критерий **доказанно инвариантен к зеркалированию, масштабу/дистанции и handedness**;
- тайминговые гейты: рука ≥120 мс, переход 20–600 мс.

Это сильнейший аргумент, что для малого геометрического набора правило может быть точнее и дешевле обучения. Наши свайпы проще (смещение одной точки), поэтому правило + окно + кулдаун обосновано.

**Fan et al., 2024** (Scientific Reports 14:27592): FastDTW + BiLSTM снижает WER на **21.26%** против DTW-HMM и на **11.53%** против LSTM-A, при GFLOPs ≈ **1/13** от VAC и **1/57** от STMC. То есть DTW-HMM — рабочий, но измеримо более слабый baseline; для 4 свайпов его сложность не оправдана.

**Gil-Martín et al., 2025**: представление скоростью — худшее (**72.93%**). Для свайпа нужно использовать **смещение позиции landmark'а за окно**, а не мгновенную скорость.

**DHG-14/28 и SHREC'17** (de Smedt et al., 2016/2017): ~2 800 последовательностей, 14/28 классов, skeleton-only точность ~81.9–94.05%. Динамика ≥80% на бенчмарках нормальна, но там depth/3D-скелет и 14–28 классов — несопоставимо с нашими 4 свайпами.

**Вывод.** Для v1: детерминированный детектор свайпов на смещении landmark 9, без DTW/HMM/LSTM. Обучение temporal-модели — только если после измерения rule-based recall окажется ниже цели и появится размеченный набор в тысячи клипов.

### 2.3. Методология оценки: как получаются и как инфлируются 99%

- **Varga, 2026** (arXiv 2602.17854): система с заявленными >99% на 6 субъектах и 10 жестах обязана этим **frame-level random split 90/10** с перекрытием субъектов. Диагностические признаки: test accuracy выше train и почти диагональная confusion matrix. Утечка найдена как минимум в **294 статьях** (Kapoor & Narayanan). Рекомендуемый стандарт — subject-wise split HaGRID **76% train / 9% val / 15% test**.
- **Gil-Martín, 2025**: Subject-Wise Cross Validation, отчёт **mean ± std по фолдам** (например, 84.66 ± 1.09%), а не одна цифра.
- **Foteinos et al., 2026** (arXiv 2507.04465, обзор 278 работ): формально различает **static**, **isolated dynamic** (pre-segmented) и **continuous dynamic** (unsegmented stream). Прямое сравнение accuracy между работами некорректно: разные датасеты, препроцессинг и отчётность. Статические датасеты малы и неразнообразны, поэтому в реальных условиях деградация вероятна.
- **EgoGesture, 2018**: пример корректного split по SubjectID в пропорции 3:1:1 (14 416 / 4 768 / 4 977 сэмплов).

**Размер выборки для заявления о ≥80%** (расчёт по стандартной формуле Вальда, не цитата из статьи; для малых n лучше Wilson/Clopper–Pearson и запас 10–20%):

| Наблюдаемая точность | Полуширина 95% ДИ | Независимых клипов |
|---|---|---|
| 0.80 | ±5 п.п. | **246** |
| 0.80 | ±3 п.п. | **683** |
| 0.80 | ±2 п.п. | **1 537** |
| 0.85 | ±5 п.п. | **196** |
| 0.90 | ±5 п.п. | **138** |
| 0.50 (худший случай) | ±5 п.п. | **385** |

Важно: это клипы/события, а не кадры. 30 FPS × 3 с видео не дают 90 независимых наблюдений. Если нужны per-class выводы для 12 классов (7 статических + Unknown + 4 свайпа), потребуется ~200–250 клипов **на класс**, то есть ~2 400–3 000 held-out клипов.

### 2.4. Публичные датасеты

| Датасет | Масштаб | Классы | Условия | Split / лицензия | Пригодность |
|---|---|---|---|---|---|
| **Jester** (Materzynska et al., 2019) | 148 092 клипа, >1 300 актёров | 27, включая свайпы up/down/left/right | Домашние условия, веб-камеры | 8:1:1; лицензия не подтверждена (часто non-commercial) | Лучший для свайпов/pretraining |
| **EgoGesture** (Zhang et al., 2018) | 2 081 видео, 24 161 сэмпл, 50 субъектов | 83 | 640×480 @30 FPS, 6 сцен | Subject-wise 3:1:1; research-only | Эталон протокола; эгоцентрический вид |
| **HaGRID** (Kapitanov et al., 2024) | 552 992 изображения, 37 583 субъекта | 18 + no_gesture | 0.5–4 м, естественный свет | 76/9/15 по user_id; лицензия не подтверждена | Лучший для статики и проверки дистанции |
| **SHREC'17** (de Smedt et al., 2017) | ~2 800 последовательностей, 28 участников | 14 | Depth + skeleton, RealSense | Только правши | Ограниченно: depth, не RGB |
| **DHG-14/28** (de Smedt et al., 2016) | ~2 800 последовательностей | 14/28 | Depth + 3D skeleton | — | Контекст для динамики |
| **IPN Hand** (Cao et al., 2021) | 50 субъектов | 13 | RGB | Subject-wise CV в Gil-Martín | Хорош для 7 статических классов |
| **NVGesture** | 1 532 инстанса, 20 субъектов | 25 | RGB-D/IMU, автомобиль | — | Низкий приоритет |

**Вывод.** Своя веб-камера 640×480 ближе всего к EgoGesture по разрешению/FPS и к HaGRID по дистанции. Jester полезен для свайпов, но его лицензию нужно проверить до включения в репозиторий.

### 2.5. Задокументированные failure modes

- **Pu, Chong & Lim, 2023** (arXiv 2303.04566): на чистых изображениях MediaPipe Hands даёт precision **98.69%**, recall **95.38%**, F1 **97.00%**; при диагональном motion blur ≥50% рук не детектируются (>80% для BodyHands); окклюзия всего 4 суставов большого пальца снижает recall на **~20%** (FreiHand) и **~40%** (Panoptic); сильная недоэкспозиция ломает детектор на >50% рук. Главные факторы — освещение, окклюзия, blur.
- **VERA-Hand, 2026** (arXiv 2610.32517, принят WACV 2027): 6 оценщиков, 10 690 верифицированных аннотаций; **ни один не доминирует**, ранжирование меняется по измерениям; cross-hand overlap в >85% кадров; страдает temporal stability. Покадровая точность landmark'ов переоценивает пригодность.
- **Thakur, 2026**: классические skin-color/contour пайплайны чувствительны к освещению, фону и тону кожи; learned landmark estimation убирает эту зависимость на входе.
- **HaGRID, 2024**: дистанция 0.5–4 м и освещение — первоклассные переменные, а не шум; фиксированный нормализованный порог нужно проверять на разных дистанциях.
- **Foteinos et al., 2026**: lighting, viewpoint, hand appearance; статические датасеты малы, деградация в неконтролируемой среде ожидаема.
- Количественного исследования bias по тону кожи именно для MediaPipe Hands найти не удалось — **не verified**.

**Вывод.** Движок обязан иметь состояние «руки нет / низкая уверенность», а не форсировать метку; K=5 confirm/release и кулдаун должны абсорбировать 20–40% пропусков. Тест-сет обязан включать свет, дистанцию, фон и частичную окклюзию.

---

## 3. Инженерные факты MediaPipe

### 3.1. Версии и Python 3.14

- **mediapipe 1.2.0** загружен 2026-10-27; classifiers включают **Python 3.14** (и 3.9–3.13); wheels `py3-none-*`, `requires_python: null`. [ОФ: PyPI JSON]
- Актуальная версия на 2026-11-17 — **1.2.3** (2026-11-11); до неё 1.2.2 (11-03), 1.2.0 (10-27), 1.1.1 (10-14), 1.0.0 (07-27), 0.10.35 (04-27). [ОФ: PyPI]
- v1.0.0: стандартизованные enum RunningMode, namespacing для Tasks C/Python API, удалены Python GenAI-компоненты, сборка с OpenCV 5. [ОФ: release notes]
- v1.2.0: «Upgrade OpenCV to 4.10», F16 ImageFrame, исправления утечек GPU, telemetry. Зависимости: absl-py~=2.3, numpy, sounddevice~=0.5, flatbuffers~=25.9, **opencv-contrib-python без пина**. [ОФ: release notes / PyPI]
- **Явного списка breaking changes для GestureRecognizer/HandLandmarker нет.** PyPI-классификатор — декларация, не доказательство работоспособности: нужен smoke-test на Python 3.14, желательно пин 1.2.3.

### 3.2. Точность модели

- Model card (PDF 2022-11-09) **не содержит таблицы точности по жестам**. Публикует fairness SS-F1: **95.5%** (skin tone, диапазон 94.3–97.8), **93.9%** (gender expression, 93.1–94.4). По тонам: 1–2 95.2, 3 97.8, 4 96.1, 5 95.1, 6 95.4, 7 94.3, 8 94.6, 9–10 95.8. [ОФ]
- Официальная статья (Sung et al., arXiv 2111.00038, 2021): NN-классификатор — **87.9% mean recall на 6 статических жестах при 1% FPR**; эвристический — 0.86% FPR / 44.4% recall. Выборка: 1 882 клипа, **всего 18 пользователей**, ограниченное разнообразие фона. 30 FPS на мобильных. [РЕЦ]
- Классы: None, Closed_Fist, Open_Palm, Pointing_Up, Thumb_Down, Thumb_Up, Victory, ILoveYou. Рука есть, жест не распознан → `None`; руки нет → пустой результат.
- Классификатор потребляет **1×63 нормализованных 3D landmark'ов + скаляр handedness + 1×63 world landmarks**; «No image data was directly input into the model». Входы бандла 192×192 и 224×224, float16. [ОФ]

**Ни 95.5%, ни 87.9% не являются гарантией 80% на нашем 7-классовом наборе с desktop-вебкамерой.** Это верхние ориентиры.

### 3.3. Пороги

| Опция | Смысл | Default | Куда мапить |
|---|---|---|---|
| `canned_gestures_classifier_options.score_threshold` | минимум score классификатора жестов | **0** | наши `min_confidence=0.60` |
| `min_hand_detection_confidence` | порог palm detection | 0.5 | оставить 0.5 |
| `min_hand_presence_confidence` | порог presence; ниже — повторный palm detection | 0.5 | оставить 0.5 |
| `min_tracking_confidence` | IoU между кадрами для переиспользования трека | 0.5 | оставить 0.5; выше — надёжнее, но медленнее |

Это **последовательные независимые гейты**, а не одна уверенность. Мапить 0.60 нужно только на `score_threshold`; три hand-порога трогать без данных не стоит. [ОФ + синтез]

### 3.4. VIDEO vs LIVE_STREAM

- `IMAGE`: stateless, сбрасывает tracking, `recognize(image)`.
- `VIDEO`: каждый кадр, **без дропов**, монотонные timestamp'ы, `recognize_for_video(image, ts)`.
- `LIVE_STREAM`: async, **дропает кадры при занятости**, `recognize_async(image, ts)` + `result_callback(result, output_image, timestamp_ms)`; колбэк не гарантирован на каждый входной кадр. Timestamp'ы обязаны монотонно возрастать, иначе `ValueError`. [ОФ]

Для v1: **VIDEO** — детерминизм, тестируемость, предсказуемая событийная семантика. Если p95 end-to-end превысит 33 мс, переключиться на LIVE_STREAM и принять дропы как цену низкой задержки.

### 3.5. Зеркалирование и handedness — противоречие

- Текущие task-гайды: «Left and Right handedness correspond to the subject's hands, not the viewer. **Passing a horizontally mirrored image will invert these outputs**».
- Legacy Hands doc: «handedness is determined **assuming the input image is mirrored**, i.e., taken with a front-facing/selfie camera… **If it is not the case, please swap** the handedness output».
- Оба источника официальные, но относятся к разным поколениям API. **Разрешить физическим тестом**: показать заведомо левую руку, сравнить вывод при зеркальном и незеркальном кадре. До теста не хардкодить инверсию. Для свайпов направление определяется знаком смещения в **отображаемых** координатах, поэтому зеркалирование не меняет воспринимаемое направление, но это тоже проверить. [ОФ]

### 3.6. Латентность

| Что | Значение | Источник |
|---|---|---|
| GestureRecognizer, Pixel 6, CPU | **16.76 мс** | [ОФ] task guide |
| GestureRecognizer, Pixel 6, GPU | 20.87 мс (GPU медленнее) | [ОФ] |
| HandLandmarker full, Pixel 6, CPU / GPU | 17.12 / 12.27 мс | [ОФ] |
| Legacy Hands LITE, Windows, 0.10.20 | 35–27 мс | [ТРЕТ] GitHub issue #5789 |
| Бюджет 30 FPS | 33.3 мс на весь тракт | расчёт |
| Бюджет 60 FPS | 16.7 мс — официального запаса нет | расчёт |

Оптимизации с доказанным эффектом: LIVE_STREAM с дропом кадров; переиспользование bbox и повторный palm detection только при потере трека; throttling детекции ниже частоты keypoints; повышение `min_tracking_confidence` (надёжнее, но медленнее). Официальных бенчмарков ROI/downscale/отдельного inference-потока для нашего стека нет. GPU delegate в Linux Python wheel 1.2.x **не подтверждён** — планировать CPU. [ОФ]

### 3.7. Ограничения модели (дословно по model cards)

- Не тестировалась in-the-wild: low-end devices, **low light, motion blur**.
- Вне области: перчатки, окклюзии, украшения, тату, хна; подсчёт рук в толпе; жесты двумя руками.
- «Trained on **limited datasets** and meant for **experimental usage**».
- Ошибка растёт к кончикам пальцев и при blur/окклюзии.
- **Жесты с движением (например, помахать) явно вне области** — свайпы обязаны быть нашими.

---

## 4. Open-source репозитории

### 4.1. Кто что делает

| Репозиторий | ★ | Лицензия | Активность | Что важно |
|---|---|---|---|---|
| Kazuhito00/hand-gesture-recognition-using-mediapipe | 775 | Apache-2.0 | 2026-11-13 | Эталонный пайплайн: 21 landmark, KeyPointClassifier + PointHistoryClassifier, CSV-логирование, 16-кадровое голосование |
| Viral-Doshi/Gesture-Controlled-Virtual-Mouse | 883 | вероятно GPLv3 (не прочитано) | 2026-11-14 | Разделение camera/landmark и action-слоя; осторожно с лицензией |
| RylanBot/awesome-hands-control | 351 | MIT (предположительно) | 2026-11-05 | UX привязки жестов к шорткатам; Electron-стек |
| kinivi/tello-gesture-control | 346 | Apache-2.0 | 2026-11-10 | `GestureBuffer` + потоки; не копировать поток на каждый кадр |
| AnonymousAAArdvark/GesturePresenter | 190 | MIT | 2026-11-05 | Сервис + SDK: HTTP ingest → SocketIO fan-out, pairing, heartbeat |
| ai-forever/dynamic_gestures | 130 | **нет LICENSE** | 2026-11-17 | Лучший движок траекторий: нормировка на размер руки, 20-кадровый гейт, clear-on-fire, double-tap |
| Basasai/hand-gesture-game-controller | 21 | нет | 2026-09-27 | Доминирование оси, сброс при потере руки |
| Git-Kapish/WaveBeats | 11 | MIT (предположительно) | 2026-04-05 | Чистое разделение `gestures.py` / `actions.py` / `config.json` |
| Mostafa-Hesham1/HCI-Project-V2 | 0 | нет | 2024-12-06 | Мёртв; daemon-thread сервис + Smoother/Analyzer |
| Abinash2451/GESCON-BACKEND- | 0 | нет | 2025-09-11 | Мёртв; ZMQ DEALER + словарь команд |

### 4.2. Конкретные пороги свайпов

| Репозиторий | Порог | Окно | Кулдаун | Защита от двойного срабатывания |
|---|---|---|---|---|
| **conductor-assistant** | **0.15** норм. | **500 мс** | **1000 мс** | кулдаун + очистка истории + ≥5 сэмплов; отдельно hold 1000 мс |
| **ai-forever/dynamic_gestures** | >**1.5× размера руки** | ≥20 кадров | — | `clear()` после события; bbox-проверки направления; deque для double-tap |
| **WaveBeats** | 0.06 от ширины | история 8 | 500 мс | кулдаун + ограниченная история + MARGIN 0.02 |
| **Basasai** | 0.05 норм. | — | 0.5 с | кулдаун + `abs(dx) > abs(dy)` + сброс при потере руки |
| **naufal-alwi-p** | 30 px | — | 1.0 с | кулдаун; **антипример**: пиксельный порог, `previous_hand_x` не сбрасывается |
| **наш план** | **0.18** норм. | **400 мс** | **600 мс** | планировались confirm/release; добавить очистку и armed-состояние |

### 4.3. Сглаживание и антидребезг

- Kazuhito00: `Counter(history).most_common()` по 16 кадрам.
- conductor-assistant: hold 1000 мс + сброс при смене позы.
- WaveBeats: `MARGIN_X/Y = 0.02` как дешёвый гистерезис.
- ai-forever: `min_frames=20`, `maxlen=30`, `min_absolute_distance=1.5`.
- HCI-Project-V2 (мёртв): `gesture_cooldown=1.0`, отдельный `GestureSmoother`.
- GESCON (мёртв): EMA курсора `smoothing_factor=0.35`.
- **Ни один репозиторий не совмещает голосование с отдельным счётчиком отпускания** — эту комбинацию пишем сами.

### 4.4. Сервис + SDK

- **GesturePresenter** (MIT): `POST /send_gesture {code, gesture}` → `socketio.emit('gesture_event', {...}, room=session_id)`; `GET /generate_code` → 4-значный код; `POST /validate_code`; SocketIO `pair`/`paired`/`error`; `heartbeat`; TTL 15 минут. Антипаттерны: `cors_allowed_origins="*"`, `debug=True`, SQLite + `Thread.sleep(600)`.
- **HCI-Project-V2** (мёртв): `GestureService.start()` с daemon-потоком, `socketio.emit('gesture_event', {'gesture': ...})`, cooldown. Показывает минимальный контракт, но `max_num_hands=2` и неограниченный цикл при ошибке чтения кадра.
- **GESCON** (мёртв): ZMQ DEALER, identity `gesture-{pid}`, команды `move x y`, `click`, `double_click`, `right_click`, `drag_start`, `drag_stop`, `recent_apps_toggle`, `poller.poll(1000)`. Идея стабильного словаря команд полезна; бинарный `.exe` и отсутствие версионирования — нет.
- **Официальные mediapipe-samples** (2 889★, Apache-2.0): `recognize()` → print/visualize. Умышленно отсутствуют сглаживание, свайпы, кулдаун, схема событий, транспорт, SDK, демо-логика и измерение точности. Всё это — наш слой.

### 4.5. Чему следовать

1. **conductor-assistant** — ближайший к нашему ТЗ набор порогов и state machine.
2. **ai-forever/dynamic_gestures** — нормировка на размер руки и clear-on-fire; изучать, не вендорить (нет лицензии).
3. **GesturePresenter** — архитектура сервис+SDK и pairing/heartbeat, если понадобится мультиклиент.
4. **Kazuhito00** — нормализация landmark'ов и голосование; Apache-2.0 позволяет переиспользование.
5. **kinivi** — `GestureBuffer`; потоки только через воркер с очередью.

---

## 5. Синтез: архитектурные решения для v1

| Решение | Обоснование | Источник |
|---|---|---|
| **Статика:** MediaPipe GestureRecognizer, canned 7 жестов + None, `score_threshold=0.60`, hand-пороги 0.5 | Официальный классификатор уже решает задачу; 0.60 отсекает слабые метки, не трогая детекцию | [ОФ] |
| **Сглаживание статики:** окно последних 8 валидных предсказаний, подтверждение при ≥5 одинаковых, отпускание после 5 кадров без метки | Голосование 16 кадров у Kazuhito00; наш K=5 confirm/release; комбинация устойчивее к одиночным выбросам | [КОД], план |
| **Динамика:** правило на landmark 9 (середина ладони), смещение в нормализованных координатах, окно 400 мс, порог 0.18, минимум 5 сэмплов | Правила доказанно достаточны для малого набора; порог консервативнее наблюдённых 0.06–0.15 | [РЕЦ], [КОД] |
| **Защита свайпа:** кулдаун 600 мс + очистка истории после события + armed-состояние (пока рука не покинет зону свайпа) | Три механизма из лучших репозиториев; фазы start/end/instant ложатся на armed | [КОД] |
| **Ось:** `abs(dx) > 1.5 * abs(dy)` (и наоборот) | Диагональный тремор не должен давать два события | [КОД] |
| **Масштаб:** опционально нормировать смещение на размер руки (wrist → middle MCP) | Фиксированный порог ломается при 0.5 м vs 2 м | [КОД], HaGRID |
| **События:** immutable `{label, confidence, timestamp_ms, phase}` | Совпадает с prior art Ultraleap/MediaPipe; тестируемо | [ОФ] |
| **SDK:** `subscribe(callback)` + `async def events()`, fake source для тестов, версионированный JSON | Два идиоматических интерфейса над одним источником; без камеры в тестах | [ОФ] |
| **Транспорт:** localhost WebSocket (v1), UDS/ZMQ — опция | При 1–5 событиях/с любой транспорт даёт <1 мс; WS переносим и дружелюбен к демо | [ТРЕТ] |
| **Задержка:** цель 30 FPS; VIDEO в v1, LIVE_STREAM при p95 > 33 мс | Официальные 16.76 мс на Pixel 6 не оставляют запаса для 60 FPS на CPU | [ОФ] |
| **Демо:** свайпы ←/→ листают слайды, кулак/ладонь — edge-triggered режим с кулдауном | Паттерн из slide-демо; соответствует приемке | [КОД] |
| **Не делаем в v1:** DTW/HMM/LSTM, обучение статической модели, GPU-зависимость, две руки | Нет данных/выгоды; anti-goals проекта | [РЕЦ] |

### 5.1. Бюджет задержки (проверить локально)

| Стадия | Ориентир | Как мерить |
|---|---|---|
| Захват кадра | 5–10 мс | `time.perf_counter_ns` вокруг `read()` |
| Mirror + конверсия | <1 мс | вокруг `cv2.flip` / `cvtColor` |
| Инференс | 10–20 мс (CPU desktop — измерить) | вокруг `recognize_for_video` |
| Движок + свайп | <0.5 мс | вокруг `update()` |
| IPC + SDK | <1 мс при 1–5 Гц | timestamp события vs получение |
| Отрисовка | 3–8 мс | вокруг `imshow` |
| **End-to-end p95** | **<33 мс** | сумма стадий, 300+ кадров |

Отчёт: p50/p95/p99, FPS, dropout rate. Замеры на Pixel 6 нельзя переносить на desktop.

---

## 6. Протокол подтверждения точности ≥80%

### 6.1. Определения метрик

- **Статический клип** — окно, в котором движок выдал подтверждённую метку. Правильно, если метка совпала с ground truth; `Unknown` — отдельный класс.
- **Свайп-событие** — одно событие `phase=instant`. Правильно, если направление совпало и событие попало в допуск ±500 мс от размеченного жеста.
- **False activation** — событие при отсутствии размеченного жеста (важно для жестового управления: ложный свайп перелистнёт слайд).
- **Detection latency** — время от пика движения (по разметке) до события.
- **Dropout rate** — доля кадров без landmark'ов при наличии руки.

Основная метрика приемки — **event-level accuracy** по всем классам; дополнительно micro/macro F1, per-class precision/recall, false activations per minute, p95 задержки.

### 6.2. Дизайн тест-сета

- **Разбиение по сессиям/субъектам, не по кадрам.** Одна сессия = один участник + один световой сценарий; сессии не смешиваются между train/val/test. Настройка порогов — только на val.
- **12 классов:** 7 статических + Unknown + 4 свайпа.
- **Объём:** для общей точности ±5 п.п. — **≥250 held-out событий**; практически удобно **300** (12 классов × 25). Для per-class выводов нужно 200–250 на класс (2 400–3 000 всего) — это отдельная, более амбициозная цель.
- **Условия:** минимум 3 сценария освещения (обычное, контровое, тусклое) × 2 дистанции (0.5–1 м, 1.5–2 м) × 2 фона (простой, загруженный); хотя бы одна сессия с частичной окклюзией (пальцы сжаты/скрыты). Полный факториал не обязателен, но каждый класс должен встретиться в каждом сценарии хотя бы несколько раз.
- **Не настраивать на test.** Сначала зафиксировать пороги, затем один прогон, затем отчёт.

### 6.3. Сколько нужно для заявления

При n=300 и наблюдённой точности 85% нижняя граница 95% ДИ ≈ **80.9%** — требование «истинная точность >80%» выполнено. При 82% и n=300 нижняя граница ≈ 77.6% — точка 82% есть, а утверждения о >80% нет. Поэтому:

- **Приемка:** point estimate ≥80% на ≥300 held-out событиях.
- **Сильное утверждение:** цель 85%, чтобы нижняя граница ДИ перекрывала 80%.
- Если получено 80–84%, увеличить тест до 600–700 событий или улучшить модель; не подгонять порог на test.

### 6.4. Артефакты

- CSV/JSONL с каждым событием: `label`, `confidence`, `timestamp_ms`, `phase`, `session_id`, `ground_truth`, `correct`.
- Сводка: confusion matrix, per-class precision/recall, общая accuracy + 95% ДИ (Wilson), false activations/min, latency p50/p95.
- Сырые видео или хотя бы кадры спорных событий — для разбора ошибок.
- Скрипт воспроизведения метрик из лога (без камеры).

---

## 7. Риски и открытые вопросы

| Риск | Влияние | Действие |
|---|---|---|
| Противоречие mirroring/handedness | Неверные метки left/right; для свайпов — потенциально инвертированные направления | Физический тест до реализации; задокументировать |
| Нет per-gesture accuracy | Нельзя обещать 80% заранее | Собственный тест-сет; 85% как рабочая цель |
| Python 3.14 + mediapipe 1.2.0 | Импорт/рантайм может упасть | Smoke-test; рассмотреть пин 1.2.3 |
| GPU delegate не подтверждён | 60 FPS недостижим | Планировать 30 FPS CPU |
| Малая и однообразная выборка | Ложная уверенность | Сессии, свет, дистанция, фон; CI |
| Motion blur / окклюзия | До 40–50% потерь landmark'ов | Состояние «нет руки», confirm/release |
| Лицензии репозиториев | Юридические ограничения | Переиспользовать только MIT/Apache-2.0; остальное — идеи |
| Jester/HaGRID license не подтверждены | Нельзя включить данные в репозиторий | Проверить условия до использования |
| Canned-жесты не покрывают motion | Свайпы вне модели | Своё правило (уже в плане) |

---

## 8. Источники

### Академические

1. Zhang F. et al. MediaPipe Hands: On-device Real-time Hand Tracking. CVPRW 2020. https://arxiv.org/abs/2006.10214
2. Gil-Martín M. et al. Hand Gesture Recognition Using MediaPipe Landmarks and Deep Learning Networks. ICAART 2025. https://doi.org/10.5220/0013053500003890
3. Mahmood N. T., Jabbar M. S., Abdalrazak M. A Real-Time Hand Gesture Recognition Based on Media-Pipe and Support Vector Machine. Springer 2024. https://doi.org/10.1007/978-3-031-59707-7_23 (abstract only)
4. Kumar R., Bajpai A., Sinha A. Mediapipe and CNNs for Real-Time ASL Gesture Recognition. arXiv 2305.05296 (2023). https://arxiv.org/abs/2305.05296 (abstract only)
5. Wang Z., Wu Z., Qi R., Dou X. Lightweight Visual Dynamic Gesture Recognition System Based on CNN-LSTM-DSA. Sensors 26(5):1558, 2026. https://doi.org/10.3390/s26051558
6. Aiman U., Ahmad T. Angle based hand gesture recognition using graph convolutional network. CAVW 35(1):e2207, 2024. https://doi.org/10.1002/cav.2207 (abstract/snippet)
7. Tatlı C., Abbaszadi R. Background-Robust Static Hand Gesture Recognition with Synthetic Scene Compositing. Research Square preprint, 2026. https://doi.org/10.21203/rs.3.rs-10086694/v1 (preprint, snippet)
8. Thakur A. Frame-Synchronous Hand Gesture Detection by Projected Winding Order. arXiv 2609.13269, 2026. https://arxiv.org/abs/2609.13269
9. Fan D. et al. Continuous sign language recognition algorithm based on object detection and variable-length coding sequence. Scientific Reports 14:27592, 2024. https://doi.org/10.1038/s41598-024-78319-0
10. Varga D. On the Evaluation Protocol of "Gesture Recognition for UAV-based Rescue Operation…": A Subject-Independence Perspective. arXiv 2602.17854, 2026. https://arxiv.org/abs/2602.17854
11. Foteinos K. et al. Visual Hand Gesture Recognition with Deep Learning: A Comprehensive Review. arXiv 2507.04465, 2026. https://arxiv.org/abs/2507.04465
12. Pu M., Chong C. Y., Lim M. K. Robustness Evaluation in Hand Pose Estimation Models using Metamorphic Testing. arXiv 2303.04566, 2023. https://arxiv.org/abs/2303.04566
13. Benitez-Garcia G., Takahashi H. VERA-Hand: A Verified Multidimensional Benchmark for 2D Hand Pose Estimation in Third-Person Dynamic Gesture Videos. arXiv 2610.32517, 2026 (WACV 2027). https://arxiv.org/abs/2610.32517 (abstract only)
14. Wei L. et al. A comment on sample size calculations for binomial proportions. 2012. https://pmc.ncbi.nlm.nih.gov/articles/PMC4792103/ (snippet; таблица размеров выборки — наш расчёт)

### Датасеты

15. Materzynska J. et al. The Jester Dataset. ICCVW 2019. https://openaccess.thecvf.com/content_ICCVW_2019/html/HANDS/Materzynska_The_Jester_Dataset_A_Large-Scale_Video_Dataset_of_Human_Gestures_ICCVW_2019_paper.html
16. Zhang Y. et al. EgoGesture. IEEE TMM 20(5):1038–1050, 2018. https://doi.org/10.1109/TMM.2018.2808769
17. Kapitanov A. et al. HaGRID. WACV 2024. https://arxiv.org/abs/2206.08219
18. De Smedt Q. et al. SHREC'17 Track. 3DOR 2017. https://doi.org/10.2312/3dor.20171049
19. De Smedt Q. et al. DHG-14/28. CVPRW 2016. https://hal.science/hal-01535152
20. Cao et al. IPN Hand. IEEE 2021. https://ieeexplore.ieee.org/document/9412317

### MediaPipe / официальные

21. Gesture recognition task guide. https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer
22. Gesture recognition guide for Python. https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer/python
23. Hand landmarks detection guide. https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
24. GestureRecognizer API reference. https://ai.google.dev/edge/api/mediapipe/python/mp/tasks/vision/GestureRecognizer
25. Hand Gesture Classification model card with fairness (PDF, 2022-11-09). https://storage.googleapis.com/mediapipe-assets/gesture_recognizer/model_card_hand_gesture_classification_with_faireness_2022.pdf
26. Hand Tracking (Lite/Full) model card with fairness (PDF, 2021-10). https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20(Lite_Full)%20with%20Fairness%20Oct%202021.pdf
27. PyPI mediapipe 1.2.0 metadata. https://pypi.org/pypi/mediapipe/1.2.0/json
28. PyPI mediapipe project page. https://pypi.org/project/mediapipe/
29. MediaPipe release v1.0.0. https://github.com/google-ai-edge/mediapipe/releases/tag/v1.0.0
30. MediaPipe release v1.2.0. https://github.com/google-ai-edge/mediapipe/releases/tag/v1.2.0
31. Sung G. et al. On-device Real-time Hand Gesture Recognition. arXiv 2111.00038, 2021. https://arxiv.org/html/2111.00038v1
32. MediaPipe Hands legacy doc. https://mediapipe.readthedocs.io/en/latest/solutions/hands.html
33. Issue #5789, Reducing Latency for Hand-Tracking Solution in Python. https://github.com/google-ai-edge/mediapipe/issues/5789

### Транспорт / SDK prior art

34. goldsborough/ipc-bench. https://github.com/goldsborough/ipc-bench/blob/master/README.md
35. StackOverflow Q14973942, TCP loopback vs Unix domain socket. https://stackoverflow.com/questions/14973942/performance-tcp-loopback-connection-vs-unix-domain-socket
36. Lemire D. A simple WebSocket benchmark in Python. 2023-11-28. https://lemire.me/blog/2023/11/28/a-simple-websocket-benchmark-in-python/
37. websockets 17.3 asyncio server docs. https://websockets.readthedocs.io/en/stable/reference/asyncio/server.html
38. pyzmq docs. https://pyzmq.readthedocs.io/en/latest/api/zmq.html
39. Ultraleap LeapC Python bindings, tracking example. https://raw.githubusercontent.com/ultraleap/leapc-python-bindings/main/examples/tracking_event_example.py
40. Ultraleap "Using LeapC". https://docs.ultraleap.com/api-reference/tracking-api/leapc-guide/using-leapc.html

### Репозитории

41. Kazuhito00/hand-gesture-recognition-using-mediapipe. https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe
42. tamim2763/conductor-assistant. https://github.com/tamim2763/conductor-assistant
43. ai-forever/dynamic_gestures. https://github.com/ai-forever/dynamic_gestures
44. Git-Kapish/WaveBeats. https://github.com/Git-Kapish/WaveBeats
45. Basasai/hand-gesture-game-controller. https://github.com/Basasai/hand-gesture-game-controller
46. naufal-alwi-p/hand-detection-python. https://github.com/naufal-alwi-p/hand-detection-python
47. AnonymousAAArdvark/GesturePresenter. https://github.com/AnonymousAAArdvark/GesturePresenter
48. Mostafa-Hesham1/HCI-Project-V2. https://github.com/Mostafa-Hesham1/HCI-Project-V2
49. Abinash2451/GESCON-BACKEND-. https://github.com/Abinash2451/GESCON-BACKEND-
50. kinivi/tello-gesture-control. https://github.com/kinivi/tello-gesture-control
51. RylanBot/awesome-hands-control. https://github.com/RylanBot/awesome-hands-control
52. Viral-Doshi/Gesture-Controlled-Virtual-Mouse. https://github.com/Viral-Doshi/Gesture-Controlled-Virtual-Mouse
53. google-ai-edge/mediapipe-samples. https://github.com/google-ai-edge/mediapipe-samples

---

## Приложение A. Быстрые числа для реализации

- `score_threshold = 0.60`; `min_hand_detection/presence/tracking_confidence = 0.5`.
- Статика: окно 8, подтверждение 5, отпускание 5.
- Свайп: landmark 9; порог 0.18; окно 400 мс; кулдаун 600 мс; минимум 5 сэмплов; `abs(dx) > 1.5*abs(dy)`; очистка истории; armed-состояние.
- Событие: `{label, confidence, timestamp_ms, phase}`; фазы `start|end|instant`.
- Цель: 30 FPS, end-to-end p95 <33 мс.
- Приемка: ≥300 held-out событий, point estimate ≥80%, цель 85% (нижняя граница ДИ >80%).
- Тест: 12 классов, сессии не смешивать, 3 света × 2 дистанции × 2 фона, окклюзия.
