package com.jaato.maliengine;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.IBinder;

/**
 * Holds the process at foreground importance, so Android's cached-app freezer (and Samsung's
 * Freecess) do not freeze it while another app is in front: measured without it, the process was
 * frozen about 10 s after Settings came to the front and the engine stopped mid-generation
 * (results/run_background.txt). Hosts no logic. Ported from android-bridge's
 * BridgeForegroundService (specialUse: dataSync is capped at ~6 h/day on Android 14+).
 */
public class EngineForegroundService extends Service {
  static final int NOTIF_ID = 1;
  static final String CHANNEL_ID = "engine_status";

  @Override
  public IBinder onBind(Intent intent) {
    return null;
  }

  @Override
  public int onStartCommand(Intent intent, int flags, int startId) {
    NotificationManager nm = getSystemService(NotificationManager.class);
    nm.createNotificationChannel(
        new NotificationChannel(CHANNEL_ID, "Engine status", NotificationManager.IMPORTANCE_LOW));
    PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class),
        PendingIntent.FLAG_IMMUTABLE);
    Notification n = new Notification.Builder(this, CHANNEL_ID)
        .setSmallIcon(android.R.drawable.ic_dialog_info)
        .setContentTitle("Mali engine")
        .setContentText("On-device model active")
        .setOngoing(true)
        .setContentIntent(open)
        .build();
    startForeground(NOTIF_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
    return START_STICKY;
  }

  @Override
  public void onDestroy() {
    stopForeground(STOP_FOREGROUND_REMOVE);
    super.onDestroy();
  }
}
