
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors

ROOT = Path(__file__).resolve().parents[1]

# папка для сохранения результатов
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# SMILES метилциклогексана
SMILES = "CC1CCCCC1"

RANDOM_SEED = 42


# создание молекулы

mol = Chem.MolFromSmiles(SMILES)

if mol is None:
    raise ValueError("Не удалось создать молекулу из SMILES")

# добавляем атомы водорода в явном виде
mol = Chem.AddHs(mol)

# определяем молекулярную формулу
formula = rdMolDescriptors.CalcMolFormula(mol)

print("SMILES-запись:", SMILES)
print("Молекулярная формула:", formula)
print("Общее количество атомов:", mol.GetNumAtoms())


# опредление атомов молекулы

# информация о циклических структурах
rings = mol.GetRingInfo().AtomRings()

# находим шестичленное кольцо, состоящее из атомов углерода
six_membered_rings = [
    ring for ring in rings
    if len(ring) == 6
    and all(
        mol.GetAtomWithIdx(i).GetSymbol() == "C"
        for i in ring
    )
]

if not six_membered_rings:
    raise RuntimeError("Не удалось найти шестичленное углеродное кольцо")

# сохраняем индексы атомов кольца
ring = six_membered_rings[0]
ring_set = set(ring)

# находим атом углерода метильной группы
methyl_candidates = [
    atom for atom in mol.GetAtoms()
    if atom.GetSymbol() == "C"
    and atom.GetIdx() not in ring_set
    and any(
        neighbor.GetIdx() in ring_set
        for neighbor in atom.GetNeighbors()
    )
]

if len(methyl_candidates) != 1:
    raise RuntimeError("Не удалось однозначно определить метильную группу")

methyl_atom = methyl_candidates[0]

# Определяем атом кольца, к которому присоединена метильная группа
attached_ring_atom = next(
    neighbor for neighbor in methyl_atom.GetNeighbors()
    if neighbor.GetIdx() in ring_set
)

print("Индекс атома углерода метильной группы:", methyl_atom.GetIdx())
print("Индекс присоединённого атома кольца:", attached_ring_atom.GetIdx())
print("Индексы атомов кольца:", sorted(ring))


# создание трехмерной структуры

# Выбираем алгоритм генерации трёхмерных координат ETKDGv3
params = AllChem.ETKDGv3()

# Задаём фиксированное начальное значение генератора
params.randomSeed = RANDOM_SEED

# Используем один поток вычислений
params.numThreads = 1

# Генерируем трёхмерную структуру молекулы
conf_id = AllChem.EmbedMolecule(mol, params)

if conf_id < 0:
    raise RuntimeError("Не удалось создать трёхмерную структуру")

print("\nТрёхмерная структура создана")


# Проверяем наличие параметров силового поля MMFF94
if not AllChem.MMFFHasAllMoleculeParams(mol):
    raise RuntimeError("Параметры силового поля MMFF94 недоступны")

# Получаем параметры силового поля для молекулы
properties = AllChem.MMFFGetMoleculeProperties(
    mol,
    mmffVariant="MMFF94"
)


# оптимизация геометрии молекул

# Оптимизируем расположение атомов, стремясь найти минимум потенциальной энергии
status = AllChem.MMFFOptimizeMolecule(
    mol,
    mmffVariant="MMFF94",
    maxIters=1000,
    confId=conf_id
)

# Создаём объект силового поля
force_field = AllChem.MMFFGetMoleculeForceField(
    mol,
    properties,
    confId=conf_id
)

# Рассчитываем потенциальную энергию молекулы
energy = force_field.CalcEnergy()

print("Статус оптимизации:", status)
print(f"Потенциальная энергия MMFF94: {energy:.8f} ккал/моль")

if status == 0:
    print("Оптимизация геометрии успешно завершена")
else:
    print("Оптимизация не достигла сходимости")


# сохранение молекулярной структуры

# Добавляем описание и результаты расчёта в свойства молекулы
mol.SetProp("_Name", "Метилциклогексан - исходная структура")
mol.SetProp("SMILES", SMILES)
mol.SetProp("Энергия_MMFF94_ккал_моль", f"{energy:.8f}")
mol.SetProp("Начальное_значение_генератора", str(RANDOM_SEED))

# Указываем путь для сохранения файла
output_file = RESULTS_DIR / "methylcyclohexane_initial.sdf"

# Сохраняем молекулу в формате SDF
writer = Chem.SDWriter(str(output_file))
writer.write(mol, confId=conf_id)
writer.close()

print("Файл сохранён:")
print(output_file)
