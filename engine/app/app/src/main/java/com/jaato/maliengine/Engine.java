package com.jaato.maliengine;

/** The GPU engine (libmaliengine.so): load once, then generate from token ids. One call at a time. */
final class Engine {
  static { System.loadLibrary("maliengine"); }

  interface TokenSink { void onToken(int token); }

  /** Loads the 8-bit weights in dir (export_q8.py) with a KV cache of ctx positions; logs to log. */
  static native int nativeOpen(String dir, String log, int ctx);

  /**
   * Generates after ids with sampling {temperature, top_k, top_p, repetition_penalty, seed}; returns {new tokens
   * (-1: over capacity, -2: sampling settings out of range), prompt ms, generation ms, GPU ms per step,
   * prompt tokens reused from the previous call}.
   */
  static native double[] nativeGenerate(int[] ids, int maxNew, int[] stop, double[] sampling, TokenSink sink);

  private Engine() {}
}
