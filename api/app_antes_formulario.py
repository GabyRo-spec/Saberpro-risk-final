"""AWS Lambda handler (Python 3.12, standard library only) behind a Lambda Function URL.

Routes:  GET /health   POST /predict   GET /  (tiny demo page)
The model is a logistic regression exported to JSON (model.json). It is read from S3 when MODEL_BUCKET is set
(boto3 ships with the Lambda runtime) and from the local file otherwise, so no extra libraries have to be packaged.
"""
import json
import math
import os

_M = None


def _load():
    global _M
    if _M is None:
        bucket = os.environ.get("MODEL_BUCKET")
        if bucket:
            import boto3
            body = boto3.client("s3").get_object(Bucket=bucket, Key=os.environ.get("MODEL_KEY", "models/model.json"))["Body"].read()
            _M = json.loads(body)
        else:
            with open(os.path.join(os.path.dirname(__file__), "model", "model.json")) as f:
                _M = json.load(f)
    return _M


def _num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def vectorize(m, rec):
    """Rebuild the exact column vector the scikit-learn pipeline used (impute, indicators, scale, one-hot)."""
    nf = m["num_features"]
    raw = [_num(rec.get(f)) for f in nf]
    imputed = [r if r is not None else m["medians"][i] for i, r in enumerate(raw)]
    ind = [1.0 if raw[nf.index(f)] is None else 0.0 for f in m["indicator_features"]]
    z = [(v - mu) / sd for v, mu, sd in zip(imputed + ind, m["scaler_mean"], m["scaler_scale"])]
    for f, spec in m["cat"].items():
        val = str(rec.get(f)) if rec.get(f) is not None else "SIN_DATO"
        hit = [1.0 if val == c else 0.0 for c in spec["frequent"]]
        if spec["has_infrequent"]:
            hit.append(0.0 if any(hit) else 1.0)
        z += hit
    return z


def predict(rec):
    if not isinstance(rec, dict):
        raise ValueError("Los datos deben enviarse como un objeto JSON.")

    if not rec or not any(v is not None for v in rec.values()):
        raise ValueError("Debe proporcionar al menos un dato del estudiante.")

    m = _load()

    allowed_fields = set(m["num_features"]) | set(m["cat"].keys())
    if not any(k in allowed_fields and v is not None for k, v in rec.items()):
        raise ValueError("No se recibieron variables reconocidas del modelo.")
    for field in m["num_features"]:
        value = rec.get(field)
        if value is not None and _num(value) is None:
            raise ValueError(
                f"El campo '{field}' debe contener un número válido y finito."
            )
    z = vectorize(m, rec)
    contrib = [c * (v - r) for c, v, r in zip(m["coef"], z, m["ref_mean"]) ]
    logit = m["intercept"] + sum(c * v for c, v in zip(m["coef"], z))
    p = 1.0 / (1.0 + math.exp(-logit))
    by = {}
    for col, c in zip(m["columns"], contrib):
        by[col.split("=")[0].split("__")[0]] = by.get(col.split("=")[0].split("__")[0], 0.0) + c
    given = {k: v for k, v in by.items() if rec.get(k) is not None}      # explain only what the caller sent
    missing = sorted(k for k in by if rec.get(k) is None)
    top = sorted(given.items(), key=lambda kv: -abs(kv[1]))[:5]
    return {"risk_probability": round(p, 4), "high_risk_flag": p >= m["threshold_top20"],
            "flag_rule": "riesgo estimado dentro del 20% más alto de los estudiantes",
            "main_factors": [{"variable": k, "value": rec.get(k), "pushes": "sube el riesgo" if c > 0 else "baja el riesgo",
                              "effect_log_odds": round(c, 3)} for k, c in top],
            "missing_inputs": missing,
            "note": "Descriptivo, no causal. Sirve para priorizar apoyo, nunca para restringir oportunidades."}


_PAGE = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Riesgo Saber Pro</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 32px 16px;
      background: #f3f6fb;
      color: #172033;
      font-family: "Segoe UI", Arial, sans-serif;
    }
    main { max-width: 900px; margin: 0 auto; }
    header {
      padding: 28px;
      border-radius: 18px;
      background: linear-gradient(120deg, #12335b, #176b75);
      color: white;
      margin-bottom: 22px;
    }
    .eyebrow {
      margin: 0 0 8px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 1.5px;
      text-transform: uppercase;
      opacity: .8;
    }
    h1 { margin: 0 0 10px; font-size: clamp(25px, 4vw, 36px); }
    header p { margin: 0; line-height: 1.6; color: #e2f2f4; }
    .card {
      background: white;
      border: 1px solid #e0e7ef;
      border-radius: 16px;
      padding: 24px;
      margin-bottom: 18px;
      box-shadow: 0 8px 24px rgba(24, 48, 75, .06);
    }
    h2 { margin: 0 0 8px; font-size: 20px; }
    .help { margin: 0 0 16px; color: #5c6879; line-height: 1.5; }
    textarea {
      display: block;
      width: 100%;
      min-height: 230px;
      resize: vertical;
      padding: 16px;
      border: 1px solid #cbd5e1;
      border-radius: 10px;
      background: #fbfdff;
      color: #172033;
      font: 14px/1.6 Consolas, "Courier New", monospace;
    }
    textarea:focus {
      outline: 3px solid #c8edf0;
      border-color: #176b75;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      margin-top: 16px;
    }
    button {
      border: 0;
      border-radius: 9px;
      padding: 12px 22px;
      background: #176b75;
      color: white;
      font-size: 15px;
      font-weight: 700;
      cursor: pointer;
    }
    button:hover { background: #125660; }
    button:disabled { opacity: .6; cursor: wait; }
    .hint { color: #697586; font-size: 13px; }
    #status { margin: 14px 0 0; color: #5c6879; }
    #status.error { color: #b42318; }
    #result {
      display: none;
      margin-top: 18px;
      padding: 18px;
      border-radius: 12px;
      background: #f0f7f8;
      border: 1px solid #d4e8ea;
    }
    #result h3 { margin: 0 0 12px; font-size: 17px; }
    #result pre {
      margin: 0;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      color: #18333a;
      font: 13px/1.6 Consolas, "Courier New", monospace;
    }
    footer {
      padding: 4px 8px;
      color: #687587;
      font-size: 12px;
      line-height: 1.5;
      text-align: center;
    }
    @media (max-width: 600px) {
      body { padding: 18px 12px; }
      header, .card { padding: 20px; }
      textarea { min-height: 260px; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <p class="eyebrow">Herramienta de apoyo académico</p>
      <h1>Riesgo Saber Pro</h1>
      <p>Demo para estimar el riesgo de bajo desempeño y reconocer posibles necesidades de apoyo.</p>
    </header>

    <section class="card">
      <h2>Datos del estudiante</h2>
      <p class="help">Revisa el ejemplo o pega un objeto JSON con los datos que quieras evaluar.</p>

      <textarea id="input" spellcheck="false">{"estrato":2,"fami_educacionmadre":4,"horas_trabajo":3,"valor_matricula":2,"edad":24,
"estu_metodo_prgm":"PRESENCIAL","inst_origen":"OFICIAL NACIONAL","estu_genero":"F"}</textarea>

      <div class="actions">
        <button id="predict" onclick="predictRisk()">Predecir riesgo</button>
        <span class="hint">La respuesta aparecerá debajo.</span>
      </div>
      <p id="status" role="status"></p>

      <div id="result" aria-live="polite">
        <h3>Resultado de la predicción</h3>
        <pre id="output"></pre>
      </div>
    </section>

    <footer>
      Resultado descriptivo, no causal. La estimación puede apoyar la identificación de necesidades,
      pero no debe usarse para restringir oportunidades.
    </footer>
  </main>

  <script>
    async function predictRisk() {
      const button = document.getElementById("predict");
      const status = document.getElementById("status");
      const result = document.getElementById("result");
      const output = document.getElementById("output");
      button.disabled = true;
      button.textContent = "Calculando...";
      status.className = "";
      status.textContent = "";
      result.style.display = "none";

      try {
        const response = await fetch("/predict", {
          method: "POST",
          headers: {"content-type": "application/json"},
          body: document.getElementById("input").value
        });
        const data = await response.json();
        output.textContent = JSON.stringify(data, null, 2);
        result.style.display = "block";

        if (!response.ok) {
          status.className = "error";
          status.textContent = "No se pudo realizar la predicción. Revisa los datos ingresados.";
        } else {
          status.textContent = "Predicción completada.";
        }
      } catch (error) {
        status.className = "error";
        status.textContent = "No se pudo conectar con la API. Comprueba que el servidor siga activo.";
      } finally {
        button.disabled = false;
        button.textContent = "Predecir riesgo";
      }
    }
  </script>
</body>
</html>"""


def handler(event, context=None):
    http = event.get("requestContext", {}).get("http", {})
    method, path = http.get("method", "GET"), event.get("rawPath", "/")
    def resp(code, body, ctype="application/json"):
        return {"statusCode": code, "headers": {"content-type": ctype + "; charset=utf-8"},
                "body": body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)}
    try:
        if path.endswith("/health"):
            return resp(200, {"status": "ok"})
        if path.endswith("/predict") and method == "POST":
            return resp(200, predict(json.loads(event.get("body") or "{}")))
        if method == "GET":
            return resp(200, _PAGE, "text/html")
        return resp(404, {"error": "no encontrado"})
    except (json.JSONDecodeError, ValueError) as e:
        return resp(400, {"error": "Solicitud inválida", "detalle": str(e)[:200]})
    except Exception:
        return resp(500, {"error": "Error interno del servidor"})
