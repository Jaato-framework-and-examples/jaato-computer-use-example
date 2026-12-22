package com.jaato.maliengine;

import android.app.Activity;
import android.content.Intent;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.webkit.ConsoleMessage;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.graphics.Insets;
import android.view.WindowInsets;
import android.util.Base64;
import android.graphics.Bitmap;
import com.jaato.a11ybridge.ActionApprovals;
import com.jaato.a11ybridge.BridgeAccessibilityService;
import com.jaato.a11ybridge.state.BridgeStatus;
import com.jaato.a11ybridge.state.Prefs;
import com.jaato.a11ybridge.transport.LocalChannel;
import android.Manifest;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.provider.Settings;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;
import org.json.JSONObject;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileNotFoundException;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * A WebView whose page is served from this app's files directory (files/web, pushed with adb) at
 * https://appassets.androidplatform.net/; it can load nothing else (no other origin, no network).
 * The page reaches the GPU engine through the MaliEngine JavaScript interface: open() loads the
 * weights (files/q8real), generate() runs on one background thread and calls back
 * engineToken(req, token) for every token and engineDone(req, stats) at the end, on the page's main
 * thread. Through the MaliBridge interface the page is also the controller of the accessibility
 * service copied from android-bridge (com.jaato.a11ybridge): connect() attaches it to the
 * service's in-app LocalChannel, send(frame) passes a protocol frame to the service, and the
 * service's frames arrive as bridgeFrame(text) / bridgeBinary(base64) calls. The page passes both
 * on to its worker (engine_bridge.js).
 *
 * Above the page, a native control bar (it keeps working whatever the page or the model does):
 * the device-control status (tap: Accessibility settings, when the service is off), Stop / Allow
 * control (android-bridge's persisted CONNECT/DISCONNECT desire as a kill switch; stopping also
 * revokes every approved app), Revoke app access, and the overlay grant for the centre-screen
 * consent prompt while it is missing. It replaces android-bridge's console screen.
 */
public class MainActivity extends Activity {
  static final String TAG = "MaliEngine";
  static final String ORIGIN = "https://appassets.androidplatform.net/";
  static final int CTX = 4096;  // KV cache positions: prompt + new tokens

  private WebView web;
  private File files;
  private final ExecutorService engineThread = Executors.newSingleThreadExecutor();
  private final Handler main = new Handler(Looper.getMainLooper());
  private final PageLink pageLink = new PageLink();
  private TextView statusView;
  private Button controlBtn, overlayBtn;
  private final Runnable tick = new Runnable() {
    @Override
    public void run() {
      updateBar();
      main.postDelayed(this, 1000);
    }
  };

  @Override
  protected void onCreate(Bundle state) {
    super.onCreate(state);
    files = getExternalFilesDir(null);
    // the app creates the folders adb fills: folders adb's shell user creates are closed to this app
    new File(files, "web").mkdirs();
    new File(files, "q8real").mkdirs();
    // not frozen while another app is in front (results/run_background.txt)
    startForegroundService(new Intent(this, EngineForegroundService.class));
    WebView.setWebContentsDebuggingEnabled(true);
    web = new WebView(this);
    // the page's renderer process stays important while the WebView is hidden
    web.setRendererPriorityPolicy(WebView.RENDERER_PRIORITY_IMPORTANT, false);
    WebSettings ws = web.getSettings();
    ws.setJavaScriptEnabled(true);
    ws.setAllowFileAccess(false);
    web.setWebChromeClient(new WebChromeClient() {
      @Override
      public boolean onConsoleMessage(ConsoleMessage m) {
        Log.i(TAG, "console: " + m.message());
        return true;
      }
    });
    web.setWebViewClient(new WebViewClient() {
      // The page can control the device (MaliBridge): it must never be anything but this app's own.
      @Override
      public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest req) {
        return !req.getUrl().toString().startsWith(ORIGIN);
      }

      @Override
      public void onPageStarted(WebView v, String url, Bitmap favicon) {
        LocalChannel.detachPage(pageLink, "page_reloaded");  // a new page must connect afresh
      }

      @Override
      public WebResourceResponse shouldInterceptRequest(WebView v, WebResourceRequest req) {
        String url = req.getUrl().toString();
        if (!url.startsWith(ORIGIN)) {
          Log.w(TAG, "refused: " + url);
          return new WebResourceResponse("text/plain", null, 403, "Forbidden", new HashMap<>(), null);
        }
        String path = req.getUrl().getPath();
        File f = new File(new File(files, "web"), path.substring(1));
        Map<String, String> h = new HashMap<>();
        h.put("Cross-Origin-Opener-Policy", "same-origin");
        h.put("Cross-Origin-Embedder-Policy", "require-corp");
        h.put("Cross-Origin-Resource-Policy", "same-origin");
        try {
          return new WebResourceResponse(mime(path), null, 200, "OK", h, new FileInputStream(f));
        } catch (FileNotFoundException e) {
          Log.w(TAG, "cannot open " + f + ": " + e.getMessage());
          return new WebResourceResponse("text/plain", null, 404, "Not Found", h, null);
        }
      }
    });
    web.addJavascriptInterface(new Bridge(), "MaliEngine");
    web.addJavascriptInterface(new DeviceBridge(), "MaliBridge");
    // targetSdk 35 draws edge to edge, and a WebView ignores its own padding: pad a container
    // by the system bars instead, so the bar and the page start below the status bar
    LinearLayout root = new LinearLayout(this);
    root.setOrientation(LinearLayout.VERTICAL);
    root.addView(controlBar(), new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
        ViewGroup.LayoutParams.WRAP_CONTENT));
    root.addView(web, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
    root.setOnApplyWindowInsetsListener((v, insets) -> {
      Insets b = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
      v.setPadding(b.left, b.top, b.right, b.bottom);
      return WindowInsets.CONSUMED;
    });
    setContentView(root);
    String page = getIntent().getStringExtra("page");
    web.loadUrl(ORIGIN + (page != null ? page : "index.html"));
  }

  private LinearLayout controlBar() {
    int pad = (int) (8 * getResources().getDisplayMetrics().density);
    LinearLayout bar = new LinearLayout(this);
    bar.setOrientation(LinearLayout.HORIZONTAL);
    bar.setPadding(pad, pad / 2, pad, pad / 2);
    statusView = new TextView(this);
    statusView.setOnClickListener(v -> {
      if (!isServiceEnabled()) startActivity(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS));
    });
    bar.addView(statusView, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
    controlBtn = new Button(this);
    controlBtn.setOnClickListener(v -> {
      boolean stop = Prefs.INSTANCE.connectDesired(this);
      Prefs.INSTANCE.setConnectDesired(this, !stop);
      BridgeAccessibilityService svc = BridgeAccessibilityService.Companion.getInstance();
      if (svc != null) {
        if (stop) svc.onRevokeConsent();  // stopping also withdraws every approved app
        svc.applyConnectionDesire();
      }
      updateBar();
    });
    bar.addView(controlBtn);
    Button revoke = new Button(this);
    revoke.setText("Revoke app access");
    revoke.setOnClickListener(v -> {
      BridgeAccessibilityService svc = BridgeAccessibilityService.Companion.getInstance();
      if (svc != null) svc.onRevokeConsent();
    });
    bar.addView(revoke);
    overlayBtn = new Button(this);
    overlayBtn.setText("Show consent prompts centre-screen");
    overlayBtn.setOnClickListener(v -> startActivity(new Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
        Uri.parse("package:" + getPackageName()))));
    bar.addView(overlayBtn);
    return bar;
  }

  /** android-bridge's console status, for the bar: stopped / service off / waiting / active. */
  private void updateBar() {
    boolean desired = Prefs.INSTANCE.connectDesired(this);
    boolean enabled = isServiceEnabled();
    controlBtn.setText(desired ? "Stop control" : "Allow control");
    overlayBtn.setVisibility(Settings.canDrawOverlays(this) ? android.view.View.GONE : android.view.View.VISIBLE);
    String s;
    if (!enabled) s = "Device control: accessibility service off (tap to open Settings)";
    else if (!desired) s = "Device control: stopped";
    else if (BridgeStatus.INSTANCE.get() == BridgeStatus.Conn.CONNECTED) s = "Device control: active, for the apps you approve";
    else s = "Device control: waiting for the page";
    statusView.setText(s);
  }

  /** Whether this app's accessibility service is switched on (android-bridge's console check). */
  private boolean isServiceEnabled() {
    String on = Settings.Secure.getString(getContentResolver(), Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES);
    if (on == null) return false;
    String component = getPackageName() + "/" + BridgeAccessibilityService.class.getName();
    for (String c : on.split(":")) if (c.equalsIgnoreCase(component)) return true;
    return false;
  }

  @Override
  protected void onResume() {
    super.onResume();
    // the consent prompt and the status notification need it (android-bridge's console asked too)
    if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
      requestPermissions(new String[] {Manifest.permission.POST_NOTIFICATIONS}, 1001);
    }
    main.post(tick);
  }

  @Override
  protected void onPause() {
    super.onPause();
    main.removeCallbacks(tick);
  }

  /**
   * A launch while running (`am start ... --es page x.html`) loads that page in the running WebView:
   * the process, and the accessibility service it hosts, stay up. (A force-stop would unbind the
   * service until the user switches it off and on again.)
   */
  @Override
  protected void onNewIntent(Intent intent) {
    super.onNewIntent(intent);
    String page = intent.getStringExtra("page");
    if (page != null) web.loadUrl(ORIGIN + page);
  }

  @Override
  protected void onDestroy() {
    LocalChannel.detachPage(pageLink, "page_closed");
    super.onDestroy();
  }

  static String mime(String path) {
    if (path.endsWith(".html")) return "text/html";
    if (path.endsWith(".js") || path.endsWith(".mjs")) return "text/javascript";
    if (path.endsWith(".json")) return "application/json";
    if (path.endsWith(".wasm")) return "application/wasm";
    if (path.endsWith(".css")) return "text/css";
    return "application/octet-stream";
  }

  private void js(String code) {
    main.post(() -> web.evaluateJavascript(code, null));
  }

  final class Bridge {
    private boolean opened;  // touched on the engine thread only

    /** Loads the weights the first time; later calls answer at once. Reports the context size too. */
    @JavascriptInterface
    public void open() {
      engineThread.execute(() -> {
        long t0 = System.nanoTime();
        if (!opened) {
          int r = Engine.nativeOpen(new File(files, "q8real").getPath(), new File(files, "engine.log").getPath(), CTX);
          opened = r == 0;
        }
        js("engineOpened(" + (opened ? 0 : 1) + "," + (System.nanoTime() - t0) / 1e6 + "," + CTX + ")");
      });
    }

    /** ids and stop: comma-separated token ids; sampling: "temperature,top_k,top_p,repetition_penalty,seed". */
    @JavascriptInterface
    public void generate(int req, String ids, int maxNew, String stop, String sampling) {
      engineThread.execute(() -> {
        String[] f = sampling.split(",");
        double[] sp = new double[f.length];
        for (int i = 0; i < f.length; i++) sp[i] = Double.parseDouble(f[i].trim());
        if (sp.length != 5) throw new IllegalArgumentException("sampling needs 5 values: " + sampling);
        Log.i(TAG, "generate " + req + ": start");
        double[] st = Engine.nativeGenerate(parse(ids), maxNew, parse(stop), sp,
            token -> js("engineToken(" + req + "," + token + ")"));
        Log.i(TAG, "generate " + req + ": done, " + (int) st[0] + " tokens in " + (int) st[5] + " passes, "
            + Math.round(st[2]) + " ms, " + (int) st[4] + " prompt tokens reused");
        js("engineDone(" + req + ",[" + st[0] + "," + st[1] + "," + st[2] + "," + st[3] + "," + st[4] + "," + st[5] + "])");
      });
    }
  }

  /** The page's end of the accessibility service's LocalChannel: frames to the page. */
  final class PageLink implements LocalChannel.Page {
    @Override
    public void deliverText(String frame) {
      js("bridgeFrame(" + JSONObject.quote(frame) + ")");
    }

    @Override
    public void deliverBinary(byte[] bytes) {
      js("bridgeBinary('" + Base64.encodeToString(bytes, Base64.NO_WRAP) + "')");
    }
  }

  /** MaliBridge: the page as the controller of the accessibility service (android-bridge's protocol). */
  final class DeviceBridge {
    @JavascriptInterface
    public void connect() {
      LocalChannel.attachPage(pageLink);
    }

    /** One protocol text frame from the page; false if the service is not running or not connected. */
    @JavascriptInterface
    public boolean send(String frame) {
      return LocalChannel.fromPage(pageLink, frame);
    }

    @JavascriptInterface
    public void disconnect() {
      LocalChannel.detachPage(pageLink, "page_disconnect");
    }

    /** Ask the operator to approve one action (overlay, else notification); the answer comes back
     * as approvalAnswer(id, allow). */
    @JavascriptInterface
    public void askApproval(int id, String summary, String reason) {
      ActionApprovals.INSTANCE.ask(MainActivity.this, id, summary, reason,
          allow -> { js("approvalAnswer(" + id + "," + allow + ")"); return kotlin.Unit.INSTANCE; });
    }

    /** Withdraw an unanswered question (the controller timed out). */
    @JavascriptInterface
    public void cancelApproval(int id) {
      ActionApprovals.INSTANCE.cancel(MainActivity.this, id);
    }
  }

  static int[] parse(String csv) {
    if (csv.isEmpty()) return new int[0];
    String[] p = csv.split(",");
    int[] a = new int[p.length];
    for (int i = 0; i < p.length; i++) a[i] = Integer.parseInt(p[i].trim());
    return a;
  }
}
