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

JNIEXPORT jint JNICALL Java_com_jaato_tabletengine_Engine_nativeOpen(JNIEnv *env, jclass cls, jstring dir, jstring log,
                                                                     jint ctx) {
  const char *d = (*env)->GetStringUTFChars(env, dir, NULL), *l = (*env)->GetStringUTFChars(env, log, NULL);
  freopen(l, "a", stdout);
  setvbuf(stdout, NULL, _IOLBF, 0);
  int r = engine_open(d, ctx);
  (*env)->ReleaseStringUTFChars(env, dir, d);
  (*env)->ReleaseStringUTFChars(env, log, l);
  return r;
}

// Returns {new tokens, prompt ms, generation ms, GPU ms per step (median)}; new tokens = -1 over capacity.
JNIEXPORT jdoubleArray JNICALL Java_com_jaato_tabletengine_Engine_nativeGenerate(JNIEnv *env, jclass cls,
                                                                                 jintArray ids, jint max_new,
                                                                                 jintArray stop, jobject cb) {
  jint n = (*env)->GetArrayLength(env, ids), ns = (*env)->GetArrayLength(env, stop);
  jint *pi = (*env)->GetIntArrayElements(env, ids, NULL), *ps = (*env)->GetIntArrayElements(env, stop, NULL);
  Sink s = {env, cb, (*env)->GetMethodID(env, (*env)->GetObjectClass(env, cb), "onToken", "(I)V")};
  engine_stats st = {0};
  int g = engine_generate((const int32_t *)pi, n, max_new, (const int32_t *)ps, ns, on_token, &s, &st);
  (*env)->ReleaseIntArrayElements(env, ids, pi, JNI_ABORT);
  (*env)->ReleaseIntArrayElements(env, stop, ps, JNI_ABORT);
  jdouble out[4] = {g, st.prompt_ms, st.gen_ms, st.step_gpu_ms_med};
  jdoubleArray a = (*env)->NewDoubleArray(env, 4);
  (*env)->SetDoubleArrayRegion(env, a, 0, 4, out);
  return a;
}
