import time
import pathlib
import numpy as np
import sounddevice as sd

class StereoKeyRecorder:
    def __init__(self, sample_rate=48000):
        self.sample_rate = sample_rate
        self.window_sec = 0.300
        self.window_samples = int(self.window_sec * sample_rate)
        print('STEREO RECORDER ENGINE INITIALIZED!')

if __name__ == '__main__':
    rec = StereoKeyRecorder()
