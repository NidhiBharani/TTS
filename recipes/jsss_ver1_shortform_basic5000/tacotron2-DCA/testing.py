import os
import sys
sys.path.append("/content/TTS") #for colab. to prevent ModuleNotFound error.
import TTS
print(os.path.dirname(TTS.__file__))

output_path =  "../jsss_ver1_shortform_basic5000-1.1/"
print(output_path)

#debugging FileNotFound error on a wav file sample
filename = '/home/nidhi/Documents/animedub/audio/data/jsss_ver1/short-form/basic5000/wavs/BASIC5000_2771.wav'
print(os.stat(filename).st_size)

#debugging AssertionError in sample_rate vs sr in audio.py
import soundfile as sf
x, sr = sf.read(filename)
print(x)
print(sr)
