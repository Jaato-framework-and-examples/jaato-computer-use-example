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
import android.widget.FrameLayout;
import android.util.Base64;
import android.graphics.Bitmap;
import com.jaato.a11ybridge.transport.LocalChannel;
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
    // by the system bars instead, so the page starts below the status bar
    FrameLayout root = new FrameLayout(this);
    root.addView(web);
    root.setOnApplyWindowInsetsListener((v, insets) -> {
      Insets b = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
      v.setPadding(b.left, b.top, b.right, b.bottom);
      return WindowInsets.CONSUMED;
    });
    setContentView(root);
    String page = getIntent().getStringExtra("page");
    web.loadUrl(ORIGIN + (page != null ? page : "index.html"));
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
        Log.i(TAG, "generate " + req + ": done, " + (int) st[0] + " tokens, " + Math.round(st[2]) + " ms of steps");
        js("engineDone(" + req + ",[" + st[0] + "," + st[1] + "," + st[2] + "," + st[3] + "])");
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
  }

  static int[] parse(String csv) {
    if (csv.isEmpty()) return new int[0];
    String[] p = csv.split(",");
    int[] a = new int[p.length];
    for (int i = 0; i < p.length; i++) a[i] = Integer.parseInt(p[i].trim());
    return a;
  }
}
