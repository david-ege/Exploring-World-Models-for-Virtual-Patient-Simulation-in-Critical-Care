# Configs for data, moedels, training and locations
import data.constants as constants
# Data
CARDIOVASCULAR_DATA_PATH = '/home/bbe9928/thesis_work/world_model/data/Cardiovascular_common_subset.h5'
DATASET_DATA_PATH = '/home/bbe9928/thesis_work/world_model/data/common_stage_scaled.h5'
CHECKPOINT_DIR = '/home/bbe9928/thesis_work/world_model/checkpoints'
RESULTS_DIR = '/home/bbe9928/thesis_work/world_model/results'

DATA_PATH = CARDIOVASCULAR_DATA_PATH

MORTALITY_LABELS_PATH = '/home/bbe9928/thesis_work/world_model/data/mortality_labels.json'


#Checkpoints
BEST_CHECKPOINT = 'gru_ctx72_tgt36_h256_l2_10_09_22-50.pt' #'gru_ctx72_tgt36_h256_l2_11_08_13-04.pt'  #'gru_ctx36_tgt36_h256_l2_07_07_22-35.pt' #'gru_ctx36_tgt36_h256_l1_08_06_15-44.pt' #model checkpoint used for mortality classifier
BEST_CLASSIFIER_CHECKPOINT =  'gru_classifier_h64_do0.2_real_and_predicted_data_21_09_20-57.pt'   #'gru_classifier_h64_do0.2_real_data_14_08_18-55.pt'  #'gru_classifier_h64_do0.2_real_and_predicted_data_08_07_11-36.pt'#'lr_predicted_classifier.pkl'  #used by world model / rl / cem
def get_checkpoint_path(checkpoint = BEST_CHECKPOINT):
    return f"{CHECKPOINT_DIR}/{checkpoint}"

# Shared Settings -------------------------------------------------------------------------------
CONTEXT_STEPS = 72                  #prev 64, 36, 3 hours of context
TARGET_STEPS = 36             #CONTEXT_STEPS Need to match context steps for predictor training and rollout
# Device
DEVICE = 'cuda'

#Predictor Settings --------------------------------------------------------------------------------------------------------------------------------------------
# Model
PRED_HIDDEN_DIM = 256
PRED_NUM_LAYERS = 2 # previously 1
PRED_DROPOUT = 0.3

# Input flags
PRED_USE_CONTEXT_MASK = True  # concatenate binary observation mask to GRU input
PRED_USE_TREATMENT_MASK = True
PRED_USE_FUTURE_TREATMENT_MASK = True
PRED_USE_DELTA_T      = False  # concatenate scaled time-since-last-observation to GRU input
PRED_USE_PAT_SUMMARY = False

# Training
PRED_LEARNING_RATE = 1e-4 #peviously 5e-5 1e-4
PRED_WEIGHT_DECAY = 1e-4
PRED_BATCH_SIZE = 128 # Previously 64 
PRED_NUM_EPOCHS = 100 # Previously 50
PRED_GRAD_CLIP = 1.0
PRED_PATIENCE = 10

# scheduled sampling, uses inverse sigmoid decay
PRED_SCHEDULED_SAMPLING_K = 15
PRED_SCHEDULED_SAMPLING_ENABLED = True
PRED_SCHEDULED_SAMPLING_MIN_REAL = 0.5


# --- Classifier (GRU & LR)------------------------------------------------------------------------------------------------------------------------------------
CLASSIFIER_C = 1.0 # C for LR
# Classifier model
CLASSIFIER_HIDDEN_DIM     = 64
CLASSIFIER_NUM_LAYERS     = 1
CLASSIFIER_DROPOUT        = 0.2
CLASSIFIER_USE_CONTEXT_MASK = False
CLASSIFIER_USE_DELTA_T      = False
#Training
CLASSIFIER_LEARNING_RATE = 3e-4
CLASSIFIER_WEIGHT_DECAY  = 1e-4
CLASSIFIER_BATCH_SIZE    = 64
CLASSIFIER_NUM_EPOCHS    = 1000
CLASSIFIER_GRAD_CLIP     = 1.0
CLASSIFIER_PATIENCE      = 12

# --- CEM ----------------------------------------------------------------------------------------------------------------------------------------------------------
CEM_START_STEP = 12 * 6 #in 5min frames
CEM_NUM_STEPS = 1 #3*36 5min steps =9h in die Zukunft (+3h timeframe zum starten)
CEM_DATASET = CARDIOVASCULAR_DATA_PATH

CEM_BATCH_SIZE = 300
CEM_NUM_ITER = 50
CEM_ELITE_FRAC = .1

CEM_INIT_STDEV = 1.0
CEM_EXTRA_STDEV  = 0.5
CEM_STDEV_DECAY_TIME = 25
CEM_GAMMA_TREATMENT_SIZE = 0.0 #before: 0.02, 0.04 ,0.08, 0.00
CEM_DENSE_GAMMA = 0.5
CEM_NO_TREAT_OPTION_ENABLED = True
CEM_DOSAGE_RESOLUTION = 3     # 1 = one value per 3h window (current behavior); 6 = one value per 30 min

# --- IQL: action space (reuse the CEM-validated set) ---
IQL_ACTIONS = constants.MV_TREATMENTS          # ['IN', 'norepinephrine', 'epinephrine']
IQL_ACTION_DIM = len(IQL_ACTIONS)          # derived, not hardcoded — stays in sync automatically
IQL_SOFA_GAMMA = 6.0
IQL_MORTALITY_GAMMA=1.0
IQL_DENSE_GAMMA = 1.0
IQL_DENSE_MORTALITY_GAMMA = 1.0
IQL_SOFA_SUBDIMENSION = 'total'   # or 'cardiovascular', 'respiratory', etc.
IQL_USE_PRECOMPUTED_SOFA = False   # toggle between live windowed compute_sofa and forward-filled precomputed version
# --- IQL: network architecture ---

IQL_WINDOW_STEPS = 36       #previously 36   # 12 for 1h like CEM
IQL_HIDDEN_DIM = 256        # size of Q/V/actor's internal MLP layers — separate from PRED_HIDDEN_DIM,
                             # these are small standalone networks, not the GRU
IQL_N_HIDDEN = 2            # number of hidden layers, matches CORL's default
IQL_DROPOUT = 0.1           # CORL's reference doesn't apply dropout by default (actor_dropout=None);
                             # given your smaller dataset, worth trying — note: in the reference code
                             # this only wires into the actor's MLP, not Q or V, unless you add it there too
IQL_GRAD_CLIP  = 1.0    # matches PRED_GRAD_CLIP's precedent
IQL_PRINT_FREQ = 1000   # after how many steps to print current status, losses in the console

# --- IQL: expectile regression (the core IQL mechanism) ---
IQL_EXPECTILE_TAU = 0.8     # from the mechanical ventilation paper's primary reported config
                             # (CORL's generic default is 0.7 — 0.8 is the domain-validated choice)

# --- IQL: AWR policy extraction ---
IQL_BETA = 10              # ventilation paper's primary config (CORL default: 3.0)
IQL_EXP_ADV_MAX = 100.0       # numerical stability cap on exp(beta*advantage), CORL's fixed constant

# --- IQL: actor's Gaussian log-std bounds (numerical stability, not really "tunable") ---
IQL_LOG_STD_MIN = -5.0 #-20.0
IQL_LOG_STD_MAX = 2.0

# --- IQL: target network (Polyak averaging — distinct from the expectile tau above) ---
IQL_TARGET_TAU = 0.005      # CORL default, standard across nearly all modern actor-critic methods

# --- IQL: discounting ---
IQL_DISCOUNT = 0.99      #0.99          # standard default; with short ICU-stay horizons (~20-30 decision windows)
                             # this barely discounts anything over a stay — revisit only if results look off

# --- IQL: training ---
IQL_BATCH_SIZE = 256          # CORL default — Q/V/actor are tiny MLPs, cheap regardless of batch size
IQL_BUFFER_SIZE = 100_000     # set generously above your actual transition count; verify against the
                             # real number once you've built the transition-tuple loader (see below)
IQL_VF_LR = 5e-5             # ventilation paper's validated IQL learning rate (CORL default: 3e-4 —
IQL_QF_LR = 5e-5             # noticeably higher; worth trying if 5e-5 trains too slowly given
IQL_ACTOR_LR = 5e-5          # however many gradient steps you actually run)
IQL_ENCODER_LR = 1e-5   # smaller than IQL_QF_LR/IQL_VF_LR/IQL_ACTOR_LR — pretrained, not fresh

IQL_MAX_TIMESTEPS = 100_000   # ventilation paper's reported total gradient steps
IQL_EVAL_FREQ = 5_000         # how often to run your coverage/FQE-style check during training
IQL_BEHAVIOR_VAR_REG = 1e-3   # matches the paper's reported value
IQL_ACTOR_VAR_REG = 1e-3
IQL_N_MIXTURE_COMPONENTS = 3  #gaussian peaks to match different distributions of actions

### --- IQL - Finetuning on World Model ---
IQL_SYNTHETIC_MIX_RATIO = 0.5       # fraction of each training batch drawn from synthetic data
IQL_MORTALITY_DELTA_GAMMA = 1.0     # weight on the mortality-delta term for synthetic rewards — untested, worth sweeping later
IQL_SYNTHETIC_BUFFER_SIZE = 5000    # rotating buffer capacity
IQL_SYNTHETIC_REFRESH_EVERY = 1000  # regenerate this many new synthetic transitions every N training steps
IQL_SYNTHETIC_HOP_LEN = 12
IQL_SYNTHETIC_N_HOPS = 3

IQL_WORLD_MODEL_ROLLOUT_CHECKPOINT = 'gru_ctx72_tgt36_h256_l2_10_09_22-50.pt'
                                    #'gru_ctx72_tgt36_h256_l2_10_09_22-50.pt'
IQL_FALLBACK_ENCODER_CHECKPOINT = 'iql_04_09_17-46_step100000.pt'  # used only if a seed checkpoint has no encoder
IQL_WM_FINETUNE_STEPS = 20000

IQL_UNCERTAINTY_PENALTY = 0.1   # untested starting point — worth sweeping later, same caveat as every other new reward constant

MAP_SPO_REWARD_SCALE = 0.125 # 1/8 -> showed a mean cumulative reward of about 1.0 for survivers whole patient trajectories, which is equivalent to baseline mortality weight