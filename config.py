import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Audio folders (replace with the exact output paths from Step 1 if slightly different)
TRAIN_WAV_DIR = r"C:\Users\imcha\Downloads\DS_10283_3055\ASVspoof2017_V2_train_extracted\ASVspoof2017_V2_train"
DEV_WAV_DIR = r"C:\Users\imcha\Downloads\DS_10283_3055\ASVspoof2017_V2_dev_extracted\ASVspoof2017_V2_dev"
EVAL_WAV_DIR = r"C:\Users\imcha\Downloads\DS_10283_3055\ASVspoof2017_V2_eval_extracted\ASVspoof2017_V2_eval"

# Protocol files from your PowerShell output
TRAIN_PROTOCOL = r"C:\Users\imcha\Downloads\DS_10283_3055\protocol_V2_extracted\protocol_V2\ASVspoof2017_V2_train.trn.txt"
DEV_PROTOCOL = r"C:\Users\imcha\Downloads\DS_10283_3055\protocol_V2_extracted\protocol_V2\ASVspoof2017_V2_dev.trl.txt"
EVAL_PROTOCOL = r"C:\Users\imcha\Downloads\DS_10283_3055\protocol_V2_extracted\protocol_V2\ASVspoof2017_V2_eval.trl.txt"

N_MFCC = 40
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")