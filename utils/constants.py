from enum import IntEnum
SIDES = {"L":0, "R":1}
class Sides(IntEnum):
    L = 0
    R = 1

class Etiologies(IntEnum):
    AUTRE = 0
    AVC = 1
    DM = 2
    HYPOXIE = 3
    INFECTION = 4
    MALFORMATION = 5
    PREMATURITE = 6
    TC = 7

class IDOrigine(IntEnum):
    NEUROLOGIE = 0
    ORTHOPEDIE = 1
    NEURO_MUSCULAIRE = 2
    AUTRE = 3
    PSYCHOGENE = 4
    SAIN = 5
    DM = 6

# Localisation for treatments
class IDLocalisation(IntEnum):
    ADDUCTOR_MAGNUS = 1
    BICEPS_FEMORIS = 2
    EXTENSOR_HALLUCIS_LONGUS = 3
    FLEXOR_DIGITORUM_LONGUS = 4
    FLEXOR_HALLUCIS_LONGUS = 5
    GASTROC_SOLEUS = 6
    GASTROCNEMIUS_MEDIALIS = 7
    GASTROCNEMIUS_LATERALIS = 8
    GLUTEUS_MAXIMUS = 9
    GLUTEUS_MEDIUS = 10
    GRACILIS = 11
    HAMSTRING = 12
    ILIOPSOAS = 13
    PERONEUS_BREVIS = 14
    PERONEUS_LONGUS = 15
    RECTUS_FEMORIS = 16
    SARTORIUS = 17
    SEMITENDINOSUS = 18
    SOLEUS = 19
    TIBIALIS_ANTERIOR = 20
    TIBIALIS_POSTERIOR = 21
    VASTUS_INTERMEDIUS = 22
    VASTUS_LATERALIS = 23
    VASTUS_MEDIALIS = 24
    GASTROCNEMIUS = 25
    TENDO_ACHILLIS = 26
    FEMUR = 27
    ROTULE = 28
    TIBIA = 29
    TROCHANTER = 31
    SOUS_TALIEN = 32
    HANCHE = 33
    IPD_02 = 34
    IPD_03 = 35
    IPD_04 = 36
    T2_L4 = 37
    PIED = 39
    ADDUCTOR_LONGUS = 40
    NERF_TIBIAL = 41

class IDCote(IntEnum):
    GAUCHE = 1
    DROIT = 2
    BILATERAL = 3

class IDTypeTreatment(IntEnum):
    CHIRURGIE = 1
    TOXINE = 2

class IDSubtypeTreatment(IntEnum):
    BOTOX = 1
    DYSPORT = 2
    APONEVROTOMIE = 3
    ALLONGEMENT = 4
    DEROTATION = 5
    ABAISSEMENT = 6
    EPIPHYSIODESE = 7
    DESINSERTION = 8
    TRANSFERT = 9
    TENOTOMIE = 10
    IMPLANT = 11
    OSTEOTOMIE = 12
    TENECTOMIE = 13
    ARTHRODESE = 14
    RHIZOTOMIE_DORSALE_SELECTIVE = 15
    LIBERATION = 16
    FASCIOTOMIE = 17
    NEUROTOMIE = 18
    POMPE_A_BACLOFENE = 19

class Gender(IntEnum):
    M = 0
    F = 1

# Backward-compatible mapping used by the training code and older utility scripts.
# Values match the historical labels present in the dataset and the previous
# pipeline_config.py definition.
ETIOLOGIES = {
    "Autre": 0,
    "AVC": 1,
    "DM": 2,
    "Hypoxie": 3,
    "Infection": 4,
    "Malformation": 5,
    "Prematurite": 6,
    "TC": 7,
}

# Alias for code that expects a class-like enum container.
EtiologyMap = ETIOLOGIES
