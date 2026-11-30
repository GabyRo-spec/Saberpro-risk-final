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
*{box-sizing:border-box}
body{margin:0;padding:28px 16px;background:#f1f5f9;color:#172033;font-family:"Segoe UI",Arial,sans-serif}
main{max-width:1000px;margin:auto}
header{background:linear-gradient(120deg,#12335b,#176b75);color:white;padding:32px;border-radius:18px;margin-bottom:22px}
header small{letter-spacing:2px;font-weight:bold;opacity:.85}
h1{margin:10px 0;font-size:32px}
header p{line-height:1.6;color:#e2f2f4}
.card{background:white;border:1px solid #e0e7ef;border-radius:16px;padding:25px;margin-bottom:20px;box-shadow:0 6px 20px #18304b0d}
h2{margin-top:0;font-size:21px}
h3{font-size:16px;color:#176b75;margin-top:25px}
.help{color:#64748b;font-size:14px;line-height:1.5}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.field label{display:block;font-size:14px;font-weight:600;margin-bottom:7px}
input,select{width:100%;padding:12px;border:1px solid #cbd5e1;border-radius:9px;background:#fff;color:#172033;font-size:14px}
input:focus,select:focus{outline:2px solid #b8e3e5;border-color:#176b75}
button{border:0;border-radius:9px;padding:14px 24px;background:#176b75;color:white;font-size:15px;font-weight:bold;cursor:pointer}
button:hover{background:#125660}
button:disabled{opacity:.6;cursor:wait}
.actions{margin-top:24px}
#status{margin-top:14px;color:#64748b}
#error{color:#b42318}
#result{display:none}
.score{font-size:42px;font-weight:800;color:#176b75;margin:10px 0}
.status-pill{display:inline-block;padding:7px 12px;border-radius:20px;font-size:13px;font-weight:bold}
.alert{background:#fff0e9;color:#a33d17}
.normal{background:#e5f5ed;color:#187348}
.factor{padding:12px;background:#f5f8fa;border-radius:9px;margin:9px 0;font-size:14px}
.factor strong{color:#176b75}
.note{background:#f0f7f8;border:1px solid #d4e8ea;padding:15px;border-radius:10px;font-size:13px;line-height:1.6}
footer{text-align:center;color:#64748b;font-size:12px;padding:15px}
@media(max-width:650px){.grid{grid-template-columns:1fr}header,.card{padding:20px}h1{font-size:26px}}
</style>
</head>
<body>
<main>
<header>
<small>HERRAMIENTA DE APOYO ACADÉMICO</small>
<h1>Riesgo Saber Pro</h1>
<p>Registra la información del estudiante para obtener una estimación de su riesgo de bajo desempeño y reconocer posibles necesidades de acompañamiento.</p>
</header>

<section class="card">
<h2>Información del estudiante</h2>
<p class="help">Completa los datos que conozcas. No es necesario llenar todos los campos.</p>

<form id="studentForm">
<h3>Datos generales</h3>
<div class="grid">
<div class="field"><label>Edad (años)</label><input type="number" id="edad" min="16" max="100" placeholder="Ej. 24"></div>
<div class="field"><label>Estrato socioeconómico</label>
<select id="estrato">
<option value="">Seleccionar</option>
<option value="1">Estrato 1</option><option value="2">Estrato 2</option>
<option value="3">Estrato 3</option><option value="4">Estrato 4</option>
<option value="5">Estrato 5</option><option value="6">Estrato 6</option>
</select></div>
<div class="field"><label>Educación del padre</label>
<select id="fami_educacionpadre" class="education"></select></div>
<div class="field"><label>Educación de la madre</label>
<select id="fami_educacionmadre" class="education"></select></div>
<div class="field"><label>Horas de trabajo a la semana</label>
<select id="horas_trabajo">
<option value="">Seleccionar</option><option value="0">No trabaja</option>
<option value="1">Menos de 10 horas</option><option value="2">Entre 11 y 20 horas</option>
<option value="3">Entre 21 y 30 horas</option><option value="4">Más de 30 horas</option>
</select></div>
<div class="field"><label>Valor de la matrícula</label>
<select id="valor_matricula">
<option value="">Seleccionar</option><option value="0">No pagó matrícula</option>
<option value="1">Menos de $500.000</option>
<option value="2">Entre $500.000 y menos de $1 millón</option>
<option value="3">Entre $1 millón y menos de $2,5 millones</option>
<option value="4">Entre $2,5 y menos de $4 millones</option>
<option value="5">Entre $4 y menos de $5,5 millones</option>
<option value="6">Entre $5,5 y menos de $7 millones</option>
<option value="7">Más de $7 millones</option>
</select></div>
</div>

<h3>Condiciones del hogar</h3>
<div class="grid">
<div class="field"><label>¿Tiene acceso a internet?</label><select id="fami_tieneinternet" class="yesno"></select></div>
<div class="field"><label>¿Tiene computador?</label><select id="fami_tienecomputador" class="yesno"></select></div>
<div class="field"><label>¿Tiene automóvil?</label><select id="fami_tieneautomovil" class="yesno"></select></div>
<div class="field"><label>¿Tiene lavadora?</label><select id="fami_tienelavadora" class="yesno"></select></div>
</div>

<h3>Forma de pago de la matrícula</h3>
<p class="help">Indica las fuentes de pago que correspondan. Puedes seleccionar más de una.</p>
<div class="grid">
<div class="field"><label>¿Recibe beca?</label><select id="estu_pagomatriculabeca" class="yesno"></select></div>
<div class="field"><label>¿Paga con crédito?</label><select id="estu_pagomatriculacredito" class="yesno"></select></div>
<div class="field"><label>¿Pagan los padres?</label><select id="estu_pagomatriculapadres" class="yesno"></select></div>
<div class="field"><label>¿Paga con recursos propios?</label><select id="estu_pagomatriculapropio" class="yesno"></select></div>
</div>

<h3>Información académica</h3>
<div class="grid">
<div class="field"><label>Género</label><select id="estu_genero"><option value="">Seleccionar</option><option value="F">Femenino</option><option value="M">Masculino</option></select></div>
<div class="field"><label>Modalidad del programa</label><select id="estu_metodo_prgm"><option value="">Seleccionar</option><option>PRESENCIAL</option><option>DISTANCIA</option><option>DISTANCIA VITUAL</option></select></div>
<div class="field"><label>Origen de la institución</label><select id="inst_origen"><option value="">Seleccionar</option><option>OFICIAL NACIONAL</option><option>OFICIAL DEPARTAMENTAL</option><option>NO OFICIAL - CORPORACIÓN</option><option>NO OFICIAL - FUNDACIÓN</option></select></div>
<div class="field"><label>Tipo de institución</label><select id="inst_caracter_academico"><option value="">Seleccionar</option><option>INSTITUCIÓN TECNOLÓGICA</option><option>INSTITUCIÓN UNIVERSITARIA</option><option>UNIVERSIDAD</option></select></div>
<div class="field"><label>Área de formación</label><select id="estu_nucleo_pregrado"><option value="">Seleccionar</option>
<option>ADMINISTRACIÓN</option><option>ARQUITECTURA</option><option>CONTADURÍA PUBLICA</option><option>DERECHO Y AFINES</option><option>DISEÑO</option><option>ECONOMÍA</option><option>EDUCACIÓN</option><option>ENFERMERÍA</option><option>INGENIERÍA AMBIENTAL, SANITARIA Y AFINES</option><option>INGENIERÍA CIVIL Y AFINES</option><option>INGENIERÍA DE MINAS, METALURGIA Y AFINES</option><option>INGENIERÍA DE SISTEMAS, TELEMÁTICA Y AFINES</option><option>INGENIERÍA ELECTRÓNICA, TELECOMUNICACIONES Y AFINES</option><option>INGENIERÍA INDUSTRIAL Y AFINES</option><option>MEDICINA</option><option>OTRAS INGENIERÍAS</option><option>PSICOLOGÍA</option><option>QUÍMICA Y AFINES</option><option>SOCIOLOGÍA, TRABAJO SOCIAL Y AFINES</option>
</select></div>
<div class="field"><label>Periodo de presentación</label><select id="periodo"><option value="">Seleccionar</option><option>20183</option><option>20195</option><option>20203</option><option>20212</option><option>20222</option><option>20225</option></select></div>
</div>

<div class="actions"><button id="predict" type="submit">Calcular riesgo del estudiante</button></div>
<p id="status" role="status"></p>
</form>
</section>

<section class="card" id="result" aria-live="polite">
<h2>Resultado de la evaluación</h2>
<div class="score" id="score"></div>
<div id="flag"></div>
<p id="explanation"></p>
<h3>Factores relacionados con la estimación</h3>
<div id="factors"></div>
<div class="note">Esta estimación es descriptiva y no demuestra causas del desempeño académico. Su propósito es orientar posibles acciones de acompañamiento, nunca restringir oportunidades educativas.</div>
</section>

<footer>Proyecto académico de predicción del riesgo de bajo desempeño en Saber Pro.</footer>
</main>

<script>
const education=[
["Ninguno",0],["Primaria incompleta",1],["Primaria completa",2],
["Secundaria (Bachillerato) incompleta",3],
["Secundaria (Bachillerato) completa",4],
["Técnica o tecnológica incompleta",5],
["Técnica o tecnológica completa",6],
["Educación profesional incompleta",7],
["Educación profesional completa",8],["Postgrado",9]
];

document.querySelectorAll(".education").forEach(select=>{
select.innerHTML='<option value="">Seleccionar</option>'+education.map(x=>`<option value="${x[1]}">${x[0]}</option>`).join("");
});
document.querySelectorAll(".yesno").forEach(select=>{
select.innerHTML='<option value="">Seleccionar</option><option value="1">Sí</option><option value="0">No</option>';
});

const labels={
estrato:"Estrato socioeconómico",
fami_educacionpadre:"Educación del padre",
fami_educacionmadre:"Educación de la madre",
horas_trabajo:"Horas de trabajo",
valor_matricula:"Valor de matrícula",
edad:"Edad",
fami_tieneinternet:"Acceso a internet",
fami_tienecomputador:"Computador en el hogar",
fami_tieneautomovil:"Automóvil en el hogar",
fami_tienelavadora:"Lavadora en el hogar",
estu_pagomatriculabeca:"Pago mediante beca",
estu_pagomatriculacredito:"Pago mediante crédito",
estu_pagomatriculapadres:"Pago por los padres",
estu_pagomatriculapropio:"Pago con recursos propios",
estu_genero:"Género",
estu_metodo_prgm:"Modalidad",
inst_origen:"Origen de la institución",
inst_caracter_academico:"Tipo de institución",
estu_nucleo_pregrado:"Área de formación",
periodo:"Periodo"
};

const descriptions={
estrato:v=>"Estrato "+v,
fami_educacionpadre:v=>education.find(x=>x[1]==v)?.[0]||v,
fami_educacionmadre:v=>education.find(x=>x[1]==v)?.[0]||v,
horas_trabajo:v=>["No trabaja","Menos de 10 horas","Entre 11 y 20 horas","Entre 21 y 30 horas","Más de 30 horas"][v]||v,
valor_matricula:v=>["No pagó matrícula","Menos de $500.000","Entre $500.000 y menos de $1 millón","Entre $1 millón y menos de $2,5 millones","Entre $2,5 y menos de $4 millones","Entre $4 y menos de $5,5 millones","Entre $5,5 y menos de $7 millones","Más de $7 millones"][v]||v
};

document.getElementById("studentForm").addEventListener("submit",async function(e){
e.preventDefault();
const button=document.getElementById("predict");
const status=document.getElementById("status");
const result=document.getElementById("result");
const payload={};
const numeric=["estrato","fami_educacionpadre","fami_educacionmadre","horas_trabajo","valor_matricula","edad","fami_tieneinternet","fami_tienecomputador","fami_tieneautomovil","fami_tienelavadora","estu_pagomatriculabeca","estu_pagomatriculacredito","estu_pagomatriculapadres","estu_pagomatriculapropio"];
const categorical=["estu_genero","estu_metodo_prgm","inst_origen","inst_caracter_academico","estu_nucleo_pregrado","periodo"];

numeric.forEach(k=>{
const v=document.getElementById(k).value;
if(v!=="")payload[k]=Number(v);
});
categorical.forEach(k=>{
const v=document.getElementById(k).value;
if(v!=="")payload[k]=v;
});

if(Object.keys(payload).length===0){
status.textContent="Completa al menos un campo antes de calcular.";
return;
}

button.disabled=true;
button.textContent="Calculando...";
status.textContent="Estamos procesando la información...";
result.style.display="none";

try{
const response=await fetch("/predict",{
method:"POST",
headers:{"content-type":"application/json"},
body:JSON.stringify(payload)
});
const data=await response.json();
if(!response.ok)throw new Error(data.error||"No fue posible realizar la predicción.");

const percentage=(data.risk_probability*100).toFixed(2).replace(".",",");
document.getElementById("score").textContent=percentage+" %";
document.getElementById("flag").innerHTML=data.high_risk_flag?
'<span class="status-pill alert">Supera el umbral de alerta</span>':
'<span class="status-pill normal">No supera el umbral de alerta</span>';
document.getElementById("explanation").textContent=
"El modelo estima una probabilidad de "+percentage+" % de bajo desempeño. "+(data.high_risk_flag?"La estimación se encuentra dentro del grupo de mayor riesgo definido por el modelo.":"La estimación no alcanza el umbral de alerta definido por el modelo.");

const factors=document.getElementById("factors");
factors.innerHTML="";
if(data.main_factors&&data.main_factors.length){
data.main_factors.forEach(f=>{
const div=document.createElement("div");
div.className="factor";
const name=labels[f.variable]||f.variable;
const direction=f.pushes==="sube el riesgo"?"se relaciona con un aumento del riesgo estimado":"se relaciona con una disminución del riesgo estimado";
div.textContent=name+": "+direction+".";
factors.appendChild(div);
});
}else{
factors.textContent="No hay factores disponibles para mostrar con los datos ingresados.";
}
result.style.display="block";
status.textContent="Predicción completada correctamente.";
result.scrollIntoView({behavior:"smooth",block:"start"});
}catch(error){
status.textContent=error.message||"Ocurrió un error al conectar con el servicio.";
}finally{
button.disabled=false;
button.textContent="Calcular riesgo del estudiante";
}
});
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
