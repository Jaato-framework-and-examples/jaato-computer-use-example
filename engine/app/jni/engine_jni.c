// JNI side of the app: Engine.nativeOpen / nativeGenerate over engine.h.
// stdout (the engine's log lines) goes to <files>/engine.log.
#include <jni.h>
#include <stdio.h>
#include <stdlib.h>

#include "engine.h"

typedef struct { JNIEnv *env; jobject cb; jmethodID on_token; } Sink;

static void on_token(void *user, int32_t token) {
  Sink *s = user;
  (*s->env)->CallVoidMethod(s->env, s->cb, s->on_token, (jint)token);
}

JNIEXPORT jint JNICALL Java_com_jaato_maliengine_Engine_nativeOpen(JNIEnv *env, jclass cls, jstring dir, jstring log,
                                                                     jint ctx) {
  const char *d = (*env)->GetStringUTFChars(env, dir, NULL), *l = (*env)->GetStringUTFChars(env, log, NULL);
  freopen(l, "a", stdout);
  setvbuf(stdout, NULL, _IOLBF, 0);
  int r = engine_open(d, ctx);
  (*env)->ReleaseStringUTFChars(env, dir, d);
  (*env)->ReleaseStringUTFChars(env, log, l);
  return r;
}

// sampling: {temperature, top_k, top_p, repetition_penalty, seed} (engine.h).
// Returns {new tokens, prompt ms, generation ms, GPU ms per step (median), prompt tokens reused}; new tokens = -1 over capacity,
// -2 sampling settings out of range.
JNIEXPORT jdoubleArray JNICALL Java_com_jaato_maliengine_Engine_nativeGenerate(JNIEnv *env, jclass cls,
                                                                                 jintArray ids, jint max_new,
                                                                                 jintArray stop, jdoubleArray sampling,
                                                                                 jobject cb) {
  jint n = (*env)->GetArrayLength(env, ids), ns = (*env)->GetArrayLength(env, stop);
  jint *pi = (*env)->GetIntArrayElements(env, ids, NULL), *ps = (*env)->GetIntArrayElements(env, stop, NULL);
  Sink s = {env, cb, (*env)->GetMethodID(env, (*env)->GetObjectClass(env, cb), "onToken", "(I)V")};
  jdouble sv[5];  // temperature, top_k, top_p, repetition_penalty, seed
  (*env)->GetDoubleArrayRegion(env, sampling, 0, 5, sv);
  engine_sampling sp = {(float)sv[0], (int)sv[1], (float)sv[2], (float)sv[3], (uint64_t)sv[4]};
  engine_stats st = {0};
  int g = engine_generate((const int32_t *)pi, n, max_new, (const int32_t *)ps, ns, &sp, on_token, &s, &st);
  (*env)->ReleaseIntArrayElements(env, ids, pi, JNI_ABORT);
  (*env)->ReleaseIntArrayElements(env, stop, ps, JNI_ABORT);
  jdouble out[6] = {g, st.prompt_ms, st.gen_ms, st.step_gpu_ms_med, st.prompt_reused, st.gen_passes};
  jdoubleArray a = (*env)->NewDoubleArray(env, 6);
  (*env)->SetDoubleArrayRegion(env, a, 0, 6, out);
  return a;
}
