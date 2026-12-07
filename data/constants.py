#contants.py
## contains information about indices of the used HiRID dataset 
# ## as well as different sets of actions and measurements for the varying tasks that subsets of the world model depend on
DATETIME_IDX = [0]

DEMOGRAPHIC_IDX = [46, 198, 199, 200, 201]  # weight, admissiontime, age, sex, height

MEASUREMENT_IDX = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 29, 30,
    32,39, 40, 41, 45, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
    59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72,
    73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86,
    87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100,
    101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
    112, 113, 114
]

TREATMENT_IDX = [
    23, 31, 33, 34, 35, 36, 37, 38,  42, 43, 44,
    115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125,
    126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136,
    137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147,
    148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158,
    159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169,
    170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180,
    181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
    192, 193, 194, 195, 196, 197
]

N_MEASUREMENTS = len(MEASUREMENT_IDX)
N_TREATMENTS   = len(TREATMENT_IDX)
N_DEMOGRAPHICS = len(DEMOGRAPHIC_IDX)

TOP_14_STATISTICAL_RELEVANCE_MEASUREMENT_IDX = [0, 1, 2, 7, 24, 34, 37, 60, 74, 75, 76, 78, 79, 87]
TOP_14_STATISTICAL_RELEVANCE_TREATMENT_IDX   = [4, 8, 25, 27, 34, 35, 39, 52, 53, 58, 61, 67, 97, 101]

TOP_10_LLM_MEASUREMENT_IDX = [36, 1, 78, 50, 114, 98, 94, 105, 113, 108]
TOP_10_LLM_TREATMENT_IDX   = [61, 97, 27, 49, 4, 75, 92, 30, 99, 36]

#treatment optimization subset for cross-entropy method
CEM_TREATMENT_LOCAL_IDX = [
    1,   # IN
    14,  # norepinephrine
    15,  # epinephrine
    16,  # dobutamine
    34,  # Loop diuretics
    44,  # Propofol
    47,  # Insulin Kurzwirksam
    58,  # Heparin
]

CONTINUOUS_CEM = [1, 14, 15, 16, 44, 58]  # IN, norepi, epi, dobutamine, propofol, heparin
BINARY_CEM     = [34, 47]               #loop diuretics, insulin

CEM_TREATMENT_NAMES = [
    'IN', 'norepinephrine', 'epinephrine', 'dobutamine',
    'Loop diuretics', 'Propofol', 'Insulin Kurzwirksam', 'Heparin'
]

MV_TREATMENTS = [
    {'name': 'TV',   'local_idx': 7, 'type': 'continuous'},
    {'name': 'Peep', 'local_idx': 5, 'type': 'continuous'},
    {'name': 'FIO2', 'local_idx': 4, 'type': 'continuous'},
]

CARDIOVASCULAR_TREATMENTS = [
    {'name': 'IN',                      'local_idx': 1,  'type': 'continuous'},
    {'name': 'Incrys',                  'local_idx': 2, 'type': 'continuous'}, #not suggested by jens but possibly fitting too
    {'name': 'Incolloid',               'local_idx': 3, 'type': 'continuous'}, #looks continuous in data
    {'name': 'vasodilatators',         'local_idx': 22, 'type': 'continuous'}, #looks continuous in data
    {'name': 'Amiodaron',               'local_idx': 30, 'type': 'continuous'}, #looks continuous in data
    {'name': 'Loop diuretics',         'local_idx': 34, 'type': 'binary'}, #does look binary in data   #administration of diuretics, flow rate, pharma
    {'name': 'ACE Inhibitors',         'local_idx': 23, 'type': 'binary'}, #does look binary in data  #administration of antihypertensive agent, flow rate, pharma
]

CEM_TREATMENTS = [
    {'name': 'IN',                  'local_idx': 1,  'type': 'continuous'},
    {'name': 'norepinephrine',      'local_idx': 14, 'type': 'continuous'},
    {'name': 'epinephrine',         'local_idx': 15, 'type': 'continuous'},
   # {'name': 'dobutamine',          'local_idx': 16, 'type': 'continuous'},
   # {'name': 'Loop diuretics',      'local_idx': 34, 'type': 'binary'},
   # {'name': 'Propofol',            'local_idx': 44, 'type': 'continuous'},
   # {'name': 'Insulin Kurzwirksam', 'local_idx': 47, 'type': 'binary'},
   # {'name': 'Heparin',             'local_idx': 58, 'type': 'continuous'},
]
# SOFA Score variable indices
SOFA_MEAS_LOCAL = {
    'PaO2':       42,  # a_PO2
    'MAP':         4,  # ABPm
    'platelets':  87,  # platelet count
    'bilirubin':  64,  # bilirubine, total
    'creatinine': 58,  # creatinine
    'GCS_E':      25,  # GCS Augenöffnen
    'GCS_V':      23,  # GCS Antwort
    'GCS_M':      24,  # GCS Motorik
    'OUTurine_h':         22,
}

SOFA_TREAT_LOCAL = {
    'FiO2':           4,  
    'norepinephrine': 14,
    'epinephrine':    15,
    'dobutamine':     16,
}

SOFA_MEAS_GLOBAL = {
    'PaO2':       55,
    'MAP':         5,
    'platelets':  100,
    'bilirubin':   77,
    'creatinine':  71,
    'GCS_E':       27,
    'GCS_V':       25,
    'GCS_M':       26,
    'OUTurine_h':         24,
}

SOFA_TREAT_GLOBAL = {
    'FiO2':           35,
    'norepinephrine': 118,
    'epinephrine':    119,
    'dobutamine':     120,
}
#for mechanical ventilation task, similar to meddreamer
MAP_SPO_REWARD_GLOBAL = {
    'SpO2': 20,
    'MAP': 5,
}
#for CV - cardiovascular - task
CV_REWARD_GLOBAL = {
    'MAP': 5,
    'ST1': 16,
    'FiO2': 35,
    'PaO2': 55,
}
