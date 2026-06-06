package com.qc.posedetectionYoloNAS;

import android.media.AudioManager;
import android.media.ToneGenerator;

public class SoundPlayer {
    private static ToneGenerator toneGen;

    private static synchronized ToneGenerator getToneGenerator() {
        if (toneGen == null) {
            try {
                toneGen = new ToneGenerator(AudioManager.STREAM_MUSIC, 100);
            } catch (RuntimeException e) {
                toneGen = null;
            }
        }
        return toneGen;
    }

    public static void playBeep(int durationMs) {
        ToneGenerator tg = getToneGenerator();
        if (tg != null) {
            tg.startTone(ToneGenerator.TONE_PROP_BEEP, durationMs);
        }
    }

    public static void playBeep() {
        playBeep(150);
    }

    public static synchronized void release() {
        if (toneGen != null) {
            try {
                toneGen.release();
            } catch (RuntimeException e) {
                // ignore
            }
            toneGen = null;
        }
    }
}
