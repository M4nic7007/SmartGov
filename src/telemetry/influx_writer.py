# src/telemetry/influx_writer.py
import os
from dataclasses import dataclass
from typing import Dict, Any

from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS


# =========================
#         ENV
# =========================
@dataclass(frozen=True)
class InfluxEnv:
    url: str
    token: str
    org: str
    bucket: str


def load_influx_env() -> InfluxEnv:
    try:
        url = os.environ["INFLUX_URL"]
        token = os.environ["INFLUX_TOKEN"]
        org = os.environ["INFLUX_ORG"]
        bucket = os.environ["INFLUX_BUCKET"]
    except KeyError as e:
        raise RuntimeError(f"Variável de ambiente em falta: {e.args[0]}") from None
    return InfluxEnv(url=url, token=token, org=org, bucket=bucket)



def ts_to_ns(ts: int) -> int:
    """
    Os teus CSVs usam ts em segundos (ex: 1762182859).
    Converte para nanosegundos (Influx).
    """
    return int(ts) * 1_000_000_000


# =========================
#        WRITER
# =========================
class InfluxWriter:
    """
    Writer em batch (eficiente) + schema alinhado com CSVs.

    measurement: telemetry
    tags: subject, module, camera, model
    fields: iguais aos CSVs por módulo (+ campos opcionais de probabilidade/confiança)
    """

    def __init__(
        self,
        env: InfluxEnv,
        measurement: str = "telemetry",
        batch_size: int = 100,
        flush_interval_ms: int = 1000,
    ):
        self.env = env
        self.measurement = measurement

        self.client = InfluxDBClient(
            url=env.url,
            token=env.token,
            org=env.org,
            timeout=30_000,
        )

        self.write_api = self.client.write_api(write_options=SYNCHRONOUS)

    def close(self) -> None:
        try:
            self.write_api.close()
        finally:
            self.client.close()

    def write_point(
        self,
        *,
        module: str,
        subject: str,
        camera: str,
        model: str,
        fields: Dict[str, Any],
        ts: int,
    ) -> None:
        """
        fields: dicionário já filtrado (pick_fields), com casts corretos.
        """
        p = Point(self.measurement)

        # Tags
        p = p.tag("module", str(module))
        p = p.tag("subject", str(subject))
        p = p.tag("camera", str(camera))
        p = p.tag("model", str(model))

        # Fields (numéricos + label)
        for k, v in fields.items():
            if v is None:
                continue
            p = p.field(k, v)

        # Timestamp
        p = p.time(ts_to_ns(ts))

        self.write_api.write(bucket=self.env.bucket, org=self.env.org, record=p)


# =========================
#     SCHEMAS (CSV 1:1)
# =========================
# Nota:
# - label é inteiro (ground-truth no collect / predição no realtime)
# - adicionamos campos opcionais para análise ao vivo e posterior:
#   * face: p_fatigue
#   * hands: p_risk
#   * posture: p_bad_posture (opcional)
FACE_FIELDS = [
    "ear_left",
    "ear_right",
    "ear_mean",
    "ear_mean_1s",
    "ear_std_1s",
    "perclos_3s",
    "eye_closed",
    "label",
    "p_fatigue",      # opcional (realtime)
]

HAND_FIELDS = [
    "wrist_ext",
    "ulnar_dev",
    "finger_spread",
    "speed",
    "ext_mean_1s",
    "speed_mean_1s",
    "rest_ratio",
    "label",
    "p_risk",         # opcional (realtime)
]

POSTURE_FIELDS = [
    "trunk_deg",
    "shoulder_deg",
    "head_deg",
    "label",
    "p_bad_posture",  # opcional (realtime)
]


# =========================
#        HELPERS
# =========================
_INT_FIELDS = {"label", "eye_closed"}
_FLOAT_FIELDS = set(FACE_FIELDS + HAND_FIELDS + POSTURE_FIELDS) - _INT_FIELDS


def pick_fields(row: Dict[str, Any], allowed: list[str]) -> Dict[str, Any]:
    """
    Filtra e faz cast dos fields permitidos.
    - ignora campos não presentes (fica None -> write_point ignora)
    - label/eye_closed -> int
    - resto -> float
    """
    out: Dict[str, Any] = {}
    for k in allowed:
        if k not in row:
            out[k] = None
            continue

        v = row[k]
        if v is None:
            out[k] = None
            continue

        try:
            if k in _INT_FIELDS:
                out[k] = int(v)
            else:
                out[k] = float(v)
        except (TypeError, ValueError):
            # Não escreve valores inválidos
            out[k] = None

    return out
