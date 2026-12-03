"""Generate the final PR-8 end-to-end architecture diagram (docs/architecture_diagram.png)."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
DOCS_DIR.mkdir(exist_ok=True)


def draw_box(ax, x, y, w, h, title, body, fc="#ffffff", ec="#1e3a8a", title_color="#0f172a", lw=1.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top",
            fontsize=9.2, fontweight="bold", color=title_color, zorder=4)
    ax.text(x + w / 2, y + h / 2 - 0.014, body, ha="center", va="center",
            fontsize=7.6, color="#334155", linespacing=1.28, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#475569", rad=0.0, lx_off=0.0, ly_off=0.012):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.5",
                        color=color, lw=1.4, connectionstyle=f"arc3,rad={rad}"),
        zorder=2
    )
    if label:
        mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.0,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="#f8fafc", ec="none", alpha=0.9), zorder=5)


def main() -> None:
    fig, ax = plt.subplots(figsize=(14, 8.2), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("#f8fafc")

    # Title
    ax.text(0.5, 0.968, "Фінальна архітектура системи: AI FinTech Anti-Fraud System (ПР-8)",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0f172a")
    ax.text(0.5, 0.938, "Потік: Користувачі → Компоненти → Дані → Компонент ШІ (ПР-5/6/7) → Рішення (DP-1/2/3) → Результат",
            ha="center", va="center", fontsize=9.2, color="#475569")

    # Layer 1: Users
    draw_box(ax, 0.04, 0.79, 0.25, 0.11,
             "1. Користувач (Клієнт банку)",
             "Mobile App / Web-банкінг\nІніціює платіж (UC-1), ліміт (UC-03),\nбезпеку (UC-04) або 2FA (DP-06)",
             fc="#eff6ff", ec="#2563eb", title_color="#1d4ed8")

    draw_box(ax, 0.71, 0.79, 0.25, 0.11,
             "Фрод-аналітик (SOC / Human)",
             "Case Management UI (DP-2, UC-2)\nПерегляд TreeSHAP-тригерів,\nвердикт Fraud/Legit та заморозка",
             fc="#fefce8", ec="#ca8a04", title_color="#a16207")

    # Layer 2: Ingestion & Data
    draw_box(ax, 0.04, 0.60, 0.20, 0.12,
             "2. API Gateway",
             "TLS 1.3, JWT, Rate-Limit,\nвалідація JSON, NTP timestamp,\nдедуплікація transaction_id",
             fc="#ffffff", ec="#475569")

    draw_box(ax, 0.28, 0.60, 0.22, 0.12,
             "3. Rule-Based Pre-Filter",
             "Жорсткі правила (<5 мс):\nчорні списки, санкції, ліміти,\ngraph>=0.90 & geo>800 -> Block",
             fc="#ffffff", ec="#475569")

    draw_box(ax, 0.54, 0.60, 0.22, 0.12,
             "4. Feature Store & Data",
             "Redis + Graph DB (ПР-2 Schema):\n12/48 ознак, чек, velocity,\ngeo_vel, recipient_graph_risk",
             fc="#f0fdf4", ec="#16a34a", title_color="#15803d")

    # Layer 3: AI Component
    draw_box(ax, 0.28, 0.38, 0.44, 0.14,
             "5. Компонент ШІ: AI Fraud Scoring Engine (ПР-5 / ПР-6 / ПР-7)",
             "XGBoost + GNN граф зв'язків + TreeSHAP (avg 2.69 мс << 35 мс SLA)\n"
             "Вихід: fraud_score [0..1], risk_category, model_confidence (повнота + ентропія),\n"
             "shap_top_triggers[3], нативна обробка Missing Data (NaN)",
             fc="#eef2ff", ec="#4338ca", title_color="#3730a3", lw=2.2)

    # Layer 4: Decision Orchestrator
    draw_box(ax, 0.23, 0.19, 0.54, 0.13,
             "6. Decision Orchestrator (DP-1, ПР-7 Calibrated Policy) + Circuit Breaker (>60 мс / conf<0.50)",
             "Auto-Approve: score < 0.25 & conf >= 0.80 & graph < 0.70 & geo <= 500\n"
             "Step-Up 2FA: 0.25 <= score < 0.70 або Override (graph >= 0.70 чи geo > 500)\n"
             "Manual Review (DP-2): 0.50 <= conf < 0.80 або 0.70 <= score < 0.95  |  Hard Decline: conf >= 0.85 & score >= 0.95",
             fc="#fff1f2", ec="#dc2626", title_color="#b91c1c", lw=2.0)

    # Layer 5: Results / Outputs
    draw_box(ax, 0.03, 0.03, 0.21, 0.10,
             "Core Banking (АБС)",
             "Auto-Approve: EXECUTE\nHard Decline: BLOCK (FPR 0.30%)",
             fc="#ffffff", ec="#0f172a")

    draw_box(ax, 0.27, 0.03, 0.22, 0.10,
             "Notification Service",
             "Step-Up 2FA (DP-06):\nPush / FaceID / Біометрія / OTP",
             fc="#ffffff", ec="#0284c7", title_color="#0369a1")

    draw_box(ax, 0.52, 0.03, 0.22, 0.10,
             "Audit & Data Lake (DP-3)",
             "Незмінний лог, Kafka DLQ\n(ai_skipped:true) + MLOps CI/CD",
             fc="#faf5ff", ec="#7e22ce", title_color="#6b21a8")

    draw_box(ax, 0.77, 0.03, 0.20, 0.10,
             "Fallback Контур",
             "При conf<0.50 або >60 мс:\nRule Pre-Filter + 2FA/Review",
             fc="#fff7ed", ec="#ea580c", title_color="#c2410c")

    # Arrows
    draw_arrow(ax, 0.14, 0.79, 0.14, 0.72, "HTTPS/JWT")
    draw_arrow(ax, 0.24, 0.66, 0.28, 0.66, "payload")
    draw_arrow(ax, 0.50, 0.66, 0.54, 0.66, "valid txn")
    draw_arrow(ax, 0.65, 0.60, 0.56, 0.52, "Feature Vector", color="#16a34a", lx_off=0.06, ly_off=0.01)
    draw_arrow(ax, 0.50, 0.38, 0.50, 0.32, "score + conf + SHAP", color="#4338ca", lx_off=0.08, ly_off=0.0)

    # Orchestrator to Outputs
    draw_arrow(ax, 0.30, 0.19, 0.14, 0.13, "Execute/Block", color="#0f172a", lx_off=-0.04)
    draw_arrow(ax, 0.42, 0.19, 0.38, 0.13, "2FA", color="#0284c7", lx_off=-0.03)
    draw_arrow(ax, 0.58, 0.19, 0.63, 0.13, "Audit/DLQ", color="#7e22ce", lx_off=0.04)
    draw_arrow(ax, 0.72, 0.19, 0.86, 0.13, "Circuit Breaker", color="#ea580c", lx_off=0.04)

    # Human-in-the-loop arrow (Orchestrator -> Analyst -> Audit/Core)
    draw_arrow(ax, 0.77, 0.26, 0.85, 0.79, "DP-2 Ескалація\n(SHAP + контекст)", color="#ca8a04", rad=0.18, lx_off=0.05, ly_off=0.0)
    draw_arrow(ax, 0.80, 0.79, 0.66, 0.13, "", color="#7e22ce", rad=-0.22)

    plt.tight_layout(pad=0.3)
    out_path = DOCS_DIR / "architecture_diagram.png"
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print("Saved diagram:", out_path)


if __name__ == "__main__":
    main()
