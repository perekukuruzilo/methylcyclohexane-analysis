
import sys
import rdkit

from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors


# 1. Molecular structure
smiles = "CC1CCCCC1"

mol = Chem.MolFromSmiles(smiles)

if mol is None:
    raise ValueError("Invalid SMILES")

mol = Chem.AddHs(mol)


# 2. Environment information
print("=== ENVIRONMENT ===")
print("Python:", sys.version.split()[0])
print("Interpreter:", sys.executable)
print("RDKit:", rdkit.__version__)

print("\n=== MOLECULE ===")
print("SMILES:", smiles)
print("Formula:", rdMolDescriptors.CalcMolFormula(mol))
print("Atoms including hydrogens:", mol.GetNumAtoms())


# 3. Check MMFF94 parameters
has_mmff = AllChem.MMFFHasAllMoleculeParams(mol)

print("\n=== FORCE FIELD ===")
print("MMFF94 available:", has_mmff)

if not has_mmff:
    raise RuntimeError("MMFF94 parameters are unavailable")


# 4. Generate 3D coordinates
params = AllChem.ETKDGv3()
params.randomSeed = 42

conf_id = AllChem.EmbedMolecule(mol, params)

if conf_id < 0:
    raise RuntimeError("3D embedding failed")

print("\n3D embedding: successful")


# 5. Optimize geometry
status = AllChem.MMFFOptimizeMolecule(
    mol,
    mmffVariant="MMFF94",
    maxIters=1000
)

properties = AllChem.MMFFGetMoleculeProperties(
    mol,
    mmffVariant="MMFF94"
)

force_field = AllChem.MMFFGetMoleculeForceField(
    mol,
    properties,
    confId=conf_id
)

energy = force_field.CalcEnergy()

print("\n=== OPTIMIZATION ===")
print("Optimization status:", status)
print("Energy:", round(energy, 6), "kcal/mol")

if status == 0:
    print("Geometry optimization converged.")
else:
    print("Warning: optimization did not converge.")
