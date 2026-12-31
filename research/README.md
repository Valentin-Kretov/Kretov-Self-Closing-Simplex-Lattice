# Исследования K-SCSL

**31.12.2026 · [Последний научный аудит](https://valentin-kretov.github.io/Kretov-Self-Closing-Simplex-Lattice/audit-ru.html) · [Latest research audit](https://valentin-kretov.github.io/Kretov-Self-Closing-Simplex-Lattice/audit-en.html)**

[Ось Полноты · опыт в браузере](https://valentin-kretov.github.io/Kretov-Self-Closing-Simplex-Lattice/axis.html) · [§§48–51 · четыре сизигии и переход 30 → 72 → 27](AXIS.md)


[§§30–47 · Часы, перенос и Выворот](continuation/) · [Симулятор](https://valentin-kretov.github.io/Kretov-Self-Closing-Simplex-Lattice/lab.html) · [Код эксперимента](../pleroma27/qutrit_lab.py)


> По логике модели квантовая механика описывает состояния и переходы внутри решётки, а ОТО — изменение геометрии самой решётки.
>
> [Как читать модель](REVIEWER-RU.md) · [English guide](REVIEWER-EN.md) · [§§12–29. Геометрия и динамика](geometry/)

**Автор — [Кретов Валентин Александрович](https://orcid.org/0009-0008-8133-6169)** · [Меморандум](../README.md) · [English](../README.en.md)

[«Матрица Кретова 3.0»](https://github.com/Valentin-Kretov/Kretov-Matrix-3.0) задаёт локальное троичное ядро K-SCSL. Для воспроизведения исходного правила сохранена [ссылка на точную редакцию ядра](https://github.com/Valentin-Kretov/Kretov-Matrix-3.0/tree/25c5863794f69638cd845783c61d72fde296aca2).

| Работа | Проверка | Данные |
|---|---|---|
| [01. Что видит центр?](K-SCSL-01.md) | [Спектр, проекции и поле](verify_kscsl.py) | [Результаты](results-01.txt) |
| [02. Ноль на границе и движение внутри](K-SCSL-02.md) | [Равновесия](verify_hidden.py) · [Циклы](cycles.py) · [Сверка с ядром](crosscheck.py) | [54 строки](states.csv) · [351 цикл](cycles.csv) · [Результаты](results-02.txt) |

Из корня репозитория запустите `python3 verify.py`. Для дополнительной сверки с ядром укажите путь к его локальной копии вторым аргументом команды, например `python3 verify.py ../Kretov-Matrix-3.0`. Используется стандартная библиотека Python 3.10+. Строки со знаками и нулями в CSV читаются как текст.

## Авторская теория и формализация

[Три части препринта с дополнением](PREPRINT.txt) · [Истоки замысла](FOUNDATIONS.md) · [26 формул и физический смысл](../README.md#seams) · [Четыре предсказания](../README.md#predictions)

[Математическая формализация и открытые задачи доказательства](FORMALIZATION.md) включает действие Плеромы, межуровневый оператор и проверку обратной связи. Для [программы части II](part_ii.py), [проекции](kscsl_bridge.py) и [связанных полей](pleroma.py) дополнительно требуется NumPy.
