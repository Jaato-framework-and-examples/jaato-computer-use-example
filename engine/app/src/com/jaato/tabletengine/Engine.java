package com.jaato.tabletengine;

/** The GPU engine (libtabletengine.so): load once, then generate from token ids. One call at a time. */
final class Engine {
  static { System.loadLibrary("tabletengine"); }

  interface TokenSink { void onToken(int token); }

  /** Loads the 8-bit weights in dir (export_q8.py) with a KV cache of ctx positions; logs to log. */
  static native int nativeOpen(String dir, String log, int ctx);

  /** Generates after ids; returns {new tokens (-1: over capacity), prompt ms, generation ms, GPU ms per step}. */
  static native double[] nativeGenerate(int[] ids, int maxNew, int[] stop, TokenSink sink);

  private Engine() {}
}
