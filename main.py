# [AYAR] tensorflow ve keras uyarilarini dar kapsamda filtrele
import logging
import os
import warnings

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
warnings.filterwarnings("ignore", module=r"^(tensorflow|tf_keras|keras)(\.|$)")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("tf_keras").setLevel(logging.ERROR)


# uygulamayi baslatma
def main():
    from arayuz import IsGuvenligiUygulamasi
    from nesne_tespit import modeli_bul_ve_yukle
    from yuz_tanima import KimlikMotoru, YuzDedektoru

    yolo_model = modeli_bul_ve_yukle()
    yuz_dedektoru = YuzDedektoru()
    kimlik_motoru = KimlikMotoru(yuz_dedektoru)

    uygulama = IsGuvenligiUygulamasi(yolo_model, yuz_dedektoru, kimlik_motoru)
    uygulama.mainloop()


if __name__ == "__main__":
    main()
