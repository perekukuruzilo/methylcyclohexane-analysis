
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]

# папка для результатов
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# SMILES метилциклогексана
SMILES = "CC1CCCCC1"

# количество генерируемых конформаций
NUM_CONFORMERS = 100

# начальное значение генератора случайных чисел
RANDOM_SEED = 42


# создание молекулы

mol = Chem.MolFromSmiles(SMILES)

if mol is None:
    raise ValueError("Не удалось создать молекулу")

# Добавляем атомы водорода
mol = Chem.AddHs(mol)

# Определяем молекулярную формулу
formula = rdMolDescriptors.CalcMolFormula(mol)

print("SMILES:", SMILES)
print("Молекулярная формула:", formula)
print("Общее количество атомов:", mol.GetNumAtoms())

# настройка алгоритма ETKDGv3

# Создаём параметры алгоритма генерации структур
params = AllChem.ETKDGv3()

# Задаём фиксированное начальное значение для воспроизводимости результатов
params.randomSeed = RANDOM_SEED

params.numThreads = 1

# Отключаем удаление похожих структур на этапе генерации, чтобы сохранить все успешно созданные варианты
params.pruneRmsThresh = -1.0


# генерация конформаций

conformer_ids = AllChem.EmbedMultipleConfs(
    mol,
    numConfs=NUM_CONFORMERS,
    params=params
)

# количество успешно созданных структур
generated_count = len(conformer_ids)

print("Запрошено конформаций:", NUM_CONFORMERS)
print("Успешно сгенерировано:", generated_count)

if generated_count == 0:
    raise RuntimeError("Не удалось сгенерировать конформации")

# сохранение конформаций в SDF

output_file = RESULTS_DIR / "methylcyclohexane_conformers_initial.sdf"

# Создаём файл для записи молекулярных структур
writer = Chem.SDWriter(str(output_file))

for number, conf_id in enumerate(conformer_ids, start=1):

    # Добавляем название текущей структуры
    mol.SetProp(
        "_Name",
        f"Methylcyclohexane_conformer_{number:03d}"
    )

    # Сохраняем информацию о структуре
    mol.SetProp("conformer_id", str(conf_id))
    mol.SetProp("generation_method", "ETKDGv3")
    mol.SetProp("random_seed", str(RANDOM_SEED))
    mol.SetProp("optimization_status", "not_optimized")

    # Записываем конкретную конформацию в SDF
    writer.write(mol, confId=int(conf_id))

writer.close()

print("Количество сохранённых структур:", generated_count)
print("Метод генерации: ETKDGv3")
print("Начальное значение генератора:", RANDOM_SEED)

print("\nФайл сохранён:")
print(output_file)

if generated_count == NUM_CONFORMERS:
    print("\nВсе запрошенные структуры успешно созданы")
else:
    print("\nсоздано меньше структур, чем запрашивалось")
