import { useState, useCallback, useRef, useEffect } from "react";

function App() {
  const [dragOver, setDragOver] = useState(false);
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [liveMode, setLiveMode] = useState(false);
  const [facingMode, setFacingMode] = useState("environment");
  const videoRef = useRef(null);
  const intervalRef = useRef(null);

  const onDrop = useCallback((e) => {
    e.preventDefault();
    const f = e.dataTransfer.files?.[0];
    if (f) {
      setFile(f);
      setError(null);
    }
    setDragOver(false);
  }, []);

  const onChange = (e) => {
    const f = e.target.files?.[0];
    if (f) {
      setFile(f);
      setError(null);
    }
  };

  const onDragOver = (e) => {
    e.preventDefault();
    setDragOver(true);
  };

  const onDragLeave = () => {
    setDragOver(false);
  };

  const startCamera = async () => {
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError("Camera API not supported in this browser");
        return;
      }
      const constraintsList = [
        { video: { facingMode: { ideal: facingMode }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false },
        { video: { facingMode: { ideal: "user" } }, audio: false },
        { video: true, audio: false },
      ];
      let stream = null;
      for (const c of constraintsList) {
        try {
          // eslint-disable-next-line no-await-in-loop
          stream = await navigator.mediaDevices.getUserMedia(c);
          if (stream) break;
        } catch (_e) {}
      }
      if (!stream) {
        setError("No camera available");
        return;
      }
      const v = videoRef.current;
      if (!v) {
        setError("Video element not ready");
        return;
      }
      v.srcObject = stream;
      v.muted = true;
      v.playsInline = true;
      await new Promise((resolve) => {
        const handler = () => {
          resolve();
          v.removeEventListener("loadedmetadata", handler);
        };
        v.addEventListener("loadedmetadata", handler);
      });
      await v.play();
      setCameraActive(true);
    } catch (e) {
      const msg =
        e && e.name
          ? `${e.name}${e.message ? `: ${e.message}` : ""}`
          : "Camera access error";
      setError(msg);
    }
  };

  const stopCamera = () => {
    const v = videoRef.current;
    const stream = v && v.srcObject;
    if (stream && typeof stream.getTracks === "function") {
      stream.getTracks().forEach((t) => t.stop());
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setLiveMode(false);
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  };

  const captureAndPredict = async () => {
    if (!videoRef.current) return;
    const v = videoRef.current;
    const w = v.videoWidth || 640;
    const h = v.videoHeight || 480;
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(v, 0, 0, w, h);
    setLoading(true);
    setResult(null);
    setError(null);
    canvas.toBlob(async (blob) => {
      if (!blob) {
        setLoading(false);
        setError("Failed to capture frame");
        return;
      }
      const fileBlob = new File([blob], "frame.jpg", { type: "image/jpeg" });
      try {
        const form = new FormData();
        form.append("file", fileBlob);
        const res = await fetch("http://localhost:8000/predict", {
          method: "POST",
          body: form,
        });
        if (!res.ok) throw new Error("Request failed");
        const data = await res.json();
        setResult(data);
      } catch (err) {
        setError("Failed to get prediction");
      } finally {
        setLoading(false);
      }
    }, "image/jpeg", 0.92);
  };

  useEffect(() => {
    if (liveMode && cameraActive && !intervalRef.current) {
      intervalRef.current = setInterval(() => {
        captureAndPredict();
      }, 2000);
    }
    if ((!liveMode || !cameraActive) && intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    return () => {
      if (intervalRef.current) {
        clearInterval(intervalRef.current);
        intervalRef.current = null;
      }
    };
  }, [liveMode, cameraActive]);

  const submit = async () => {
    if (!file) {
      setError("Please select an image");
      return;
    }
    setLoading(true);
    setResult(null);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: form,
      });
      if (!res.ok) throw new Error("Request failed");
      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError("Failed to get prediction");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gray-50 flex flex-col">
      <header className="bg-white border-b">
        <div className="max-w-6xl mx-auto px-6 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="h-8 w-8 rounded-md bg-indigo-600"></div>
            <div>
              <div className="text-xl font-semibold text-gray-900 tracking-tight">SkinAI</div>
              <div className="text-xs text-gray-500">Dermatology mock assessment</div>
            </div>
          </div>
          <div className="hidden sm:block text-sm text-gray-500">
            Secure camera access on localhost
          </div>
        </div>
      </header>

      <main className="flex-1 max-w-6xl mx-auto w-full px-6 py-8">
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          <div className="space-y-6">
            <div className="bg-white rounded-xl shadow-sm border p-6">
              <div className="flex items-center justify-between">
                <h2 className="text-lg font-semibold text-gray-900">Capture</h2>
                <div className="inline-flex rounded-md shadow-sm" role="group">
                  <button
                    onClick={() => stopCamera()}
                    className="px-3 py-1.5 text-sm bg-white border rounded-l-md hover:bg-gray-50"
                  >
                    Upload
                  </button>
                  <button
                    onClick={() => startCamera()}
                    className="px-3 py-1.5 text-sm bg-white border -ml-px rounded-r-md hover:bg-gray-50"
                  >
                    Camera
                  </button>
                </div>
              </div>

              <div className="mt-4">
                <div className="relative bg-black rounded-lg overflow-hidden">
                  <video
                    ref={videoRef}
                    className={cameraActive ? "w-full h-auto max-h-[70vh] object-contain block" : "hidden"}
                    playsInline
                    muted
                  />
                  {loading && (
                    <div className="absolute inset-0 bg-black/30 flex items-center justify-center">
                      <svg
                        className="animate-spin h-8 w-8 text-white"
                        xmlns="http://www.w3.org/2000/svg"
                        fill="none"
                        viewBox="0 0 24 24"
                      >
                        <circle
                          className="opacity-25"
                          cx="12"
                          cy="12"
                          r="10"
                          stroke="currentColor"
                          strokeWidth="4"
                        ></circle>
                        <path
                          className="opacity-75"
                          fill="currentColor"
                          d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"
                        ></path>
                      </svg>
                    </div>
                  )}
                </div>

                {!cameraActive && (
                  <div
                    onDrop={onDrop}
                    onDragOver={onDragOver}
                    onDragLeave={onDragLeave}
                    className={`mt-4 border-2 border-dashed rounded-xl p-10 flex flex-col items-center justify-center text-center transition ${
                      dragOver ? "border-indigo-500 bg-indigo-50" : "border-gray-300 bg-gray-50"
                    }`}
                  >
                    <svg
                      className="w-12 h-12 text-indigo-500"
                      fill="none"
                      stroke="currentColor"
                      viewBox="0 0 24 24"
                    >
                      <path
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth="2"
                        d="M3 15a4 4 0 004 4h10a4 4 0 004-4M7 10l5-5m0 0l5 5m-5-5v12"
                      />
                    </svg>
                    <p className="mt-4 text-gray-700">Drag and drop an image here</p>
                    <p className="text-sm text-gray-500">or</p>
                    <label className="mt-4">
                      <span className="inline-block px-4 py-2 bg-indigo-600 text-white rounded-md cursor-pointer">
                        Browse
                      </span>
                      <input type="file" accept="image/*" className="hidden" onChange={onChange} />
                    </label>
                    {file && <p className="mt-3 text-sm text-gray-600">{file.name}</p>}
                    <button
                      onClick={submit}
                      className="mt-6 px-5 py-2 bg-indigo-600 text-white rounded-md hover:bg-indigo-700"
                    >
                      Predict
                    </button>
                    {error && (
                      <div className="mt-6 w-full max-w-md p-3 bg-red-50 border border-red-200 text-red-700 rounded-md text-sm">
                        {error}
                      </div>
                    )}
                  </div>
                )}

                {cameraActive && (
                  <div className="mt-4">
                    <div className="flex flex-wrap gap-3">
                      <button
                        onClick={captureAndPredict}
                        className="px-4 py-2 bg-indigo-600 text-white rounded-md hover:bg-indigo-700"
                      >
                        Capture & Predict
                      </button>
                      <button
                        onClick={() => {
                          const next =
                            facingMode === "environment" ? "user" : "environment";
                          setFacingMode(next);
                          if (cameraActive) {
                            stopCamera();
                            startCamera();
                          }
                        }}
                        className="px-4 py-2 rounded-md border bg-white text-gray-800 hover:bg-gray-50"
                      >
                        Switch Camera
                      </button>
                      <button
                        onClick={() => setLiveMode((v) => !v)}
                        className={`px-4 py-2 rounded-md border ${
                          liveMode
                            ? "bg-green-600 text-white border-green-600 hover:bg-green-700"
                            : "bg-white text-gray-800 hover:bg-gray-50"
                        }`}
                      >
                        {liveMode ? "Live On" : "Live Off"}
                      </button>
                      <button
                        onClick={stopCamera}
                        className="px-4 py-2 bg-red-600 text-white rounded-md hover:bg-red-700"
                      >
                        Stop Camera
                      </button>
                    </div>
                    <p className="mt-3 text-sm text-gray-600">
                      Position the camera for a clear, well-lit close-up of the skin area.
                    </p>
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className="space-y-6">
            <div className="bg-white rounded-xl shadow-sm border p-6">
              <h2 className="text-lg font-semibold text-gray-900">Results</h2>
              {!result && !error && (
                <div className="mt-4 text-sm text-gray-500">
                  Submit an image or capture a frame to see the assessment.
                </div>
              )}
              {error && (
                <div className="mt-4 p-4 bg-red-50 border border-red-200 text-red-700 rounded-md">
                  {error}
                </div>
              )}
              {result && (
                <div className="mt-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <div className="text-xl font-semibold text-gray-900">
                        {result.disease_name}
                      </div>
                      <div className="mt-1 text-sm text-gray-600">{result.description}</div>
                    </div>
                    <span
                      className={`px-3 py-1.5 rounded-full text-sm font-medium ${
                        result.criticality === "High"
                          ? "bg-red-100 text-red-700"
                          : result.criticality === "Medium"
                          ? "bg-yellow-100 text-yellow-700"
                          : "bg-green-100 text-green-700"
                      }`}
                    >
                      {result.criticality}
                    </span>
                  </div>
                  <div className="mt-4">
                    <div className="text-sm text-gray-700">
                      {result.action_required}
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div className="bg-white rounded-xl shadow-sm border p-6">
              <h2 className="text-lg font-semibold text-gray-900">Guidance</h2>
              <ul className="mt-3 text-sm text-gray-700 list-disc list-inside space-y-1">
                <li>Use sharp, well-lit images with minimal shadows.</li>
                <li>Avoid reflections and ensure the area fills most of the frame.</li>
                <li>This tool provides educational mock assessments, not medical diagnoses.</li>
              </ul>
            </div>
          </div>
        </div>
      </main>

      <footer className="mt-auto bg-white border-t">
        <div className="max-w-6xl mx-auto px-6 py-4 text-sm text-gray-600">
          This is an AI-powered educational tool and not a medical diagnosis.
        </div>
      </footer>
    </div>
  );
}

export default App;
