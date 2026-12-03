"""Generate final PDF report: Практична_8_Лавріненко_Максим.pdf."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "Практична_8_Лавріненко_Максим.pdf"

# Register Cyrillic-capable fonts from Windows Fonts
pdfmetrics.registerFont(TTFont("Arial", r"C:\Windows\Fonts\arial.ttf"))
pdfmetrics.registerFont(TTFont("ArialBold", r"C:\Windows\Fonts\arialbd.ttf"))

NAVY = colors.HexColor("#1e3a8a")
SLATE = colors.HexColor("#334155")
DARK = colors.HexColor("#0f172a")
LIGHT_BG = colors.HexColor("#f1f5f9")
BLUE_BG = colors.HexColor("#eff6ff")
GREEN_BG = colors.HexColor("#f0fdf4")
BORDER = colors.HexColor("#cbd5e1")


def build_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleUA", parent=base["Title"], fontName="ArialBold", fontSize=16,
            leading=20, textColor=DARK, spaceAfter=4
        ),
        "subtitle": ParagraphStyle(
            "SubUA", parent=base["Normal"], fontName="Arial", fontSize=9.5,
            leading=13, textColor=SLATE, spaceAfter=8
        ),
        "h1": ParagraphStyle(
            "H1UA", parent=base["Heading1"], fontName="ArialBold", fontSize=12.5,
            leading=16, textColor=NAVY, spaceBefore=10, spaceAfter=5
        ),
        "h2": ParagraphStyle(
            "H2UA", parent=base["Heading2"], fontName="ArialBold", fontSize=10.5,
            leading=14, textColor=DARK, spaceBefore=7, spaceAfter=3
        ),
        "body": ParagraphStyle(
            "BodyUA", parent=base["Normal"], fontName="Arial", fontSize=9.2,
            leading=13, textColor=DARK, spaceAfter=4
        ),
        "bullet": ParagraphStyle(
            "BulletUA", parent=base["Normal"], fontName="Arial", fontSize=9.0,
            leading=12.5, textColor=DARK, leftIndent=12, spaceAfter=2.5
        ),
        "tbl": ParagraphStyle(
            "TblUA", parent=base["Normal"], fontName="Arial", fontSize=8.0,
            leading=10.5, textColor=DARK
        ),
        "tbl_b": ParagraphStyle(
            "TblBUA", parent=base["Normal"], fontName="ArialBold", fontSize=8.0,
            leading=10.5, textColor=colors.white
        ),
    }


def p(text: str, style) -> Paragraph:
    return Paragraph(text, style)


def main() -> None:
    metrics = json.loads((ROOT / "results" / "evaluation_metrics.json").read_text(encoding="utf-8"))
    st = build_styles()

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    )
    story = []

    # Header
    story.append(p("Практична робота №8: Інтеграція результатів проєктування та формування завершеного проєкту складної системи з компонентом ШІ", st["title"]))
    story.append(p("<b>Предметна область:</b> Інтелектуальна система протидії фінансовому шахрайству (AI FinTech Anti-Fraud System)", st["subtitle"]))

    meta_tbl = Table(
        [[
            p("<b>Виконав:</b><br/>Лавріненко Максим,<br/>група Б2F201ДОН23", st["tbl"]),
            p("<b>База інтеграції:</b><br/>ПР-1 – ПР-7 (UC, Data, Architecture,<br/>AI Design, Prototype, Error Analysis)", st["tbl"]),
            p("<b>Ключовий компонент ШІ:</b><br/>AI Fraud Scoring Engine<br/>(XGBoost + TreeSHAP + DP-1 Policy)", st["tbl"]),
        ]],
        colWidths=[52 * mm, 68 * mm, 60 * mm],
    )
    meta_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 5))

    # Part 1: Oral defense
    story.append(p("Частина 1. Відповіді на завдання для усного виконання в аудиторії", st["h1"]))

    story.append(p("1. Короткий виступ (2–3 хв): Проблема → Система → Роль ШІ → Результат", st["h2"]))
    story.append(p(
        "• <b>Проблема:</b> статичні правила безпеки (Rule-Based Pre-Filter) не виявляють адаптивні схеми шахрайства "
        "(соціальну інженерію, дроп-мережі, компрометацію сесій) без масових хибних блокувань легітимних клієнтів.<br/>"
        "• <b>Система:</b> <i>AI FinTech Anti-Fraud System</i> — модульна система реального часу, що поєднує швидкі правила, "
        "контекст клієнта з Feature Store, ML-скоринг, оркестратор рішень (DP-1) та інтерфейс аналітика (DP-2).<br/>"
        "• <b>Роль ШІ:</b> компонент <i>AI Fraud Scoring Engine</i> (XGBoost + графові ознаки + TreeSHAP) за &lt; 3 мс оцінює "
        "ймовірність фроду (fraud_score), власну впевненість (model_confidence) та формує топ-3 причини ризику.<br/>"
        f"• <b>Результат:</b> ROC-AUC = <b>{metrics['roc_auc']}</b>, Recall = <b>{metrics['recall_050']*100:.2f}%</b>, "
        f"середня затримка = <b>{metrics['avg_latency_ms']} мс</b> (&lt; 35 мс). Після калібрування ПР-7/ПР-8 FPR у зоні Hard Decline "
        f"знизився з {metrics['pr6_hard_decline_fpr_pct']}% до <b>{metrics['pr8_hard_decline_fpr_pct']}%</b> (&lt; 0.5%), а 12 стрес-тестів пройдено на <b>12/12 (100%)</b>.",
        st["body"]
    ))

    story.append(p("2. Архітектура та основні компоненти", st["h2"]))
    story.append(p(
        "Система складається з 7 взаємопов'язаних компонентів: (1) <b>API Gateway</b> (TLS, JWT, валідація, дедуплікація); "
        "(2) <b>Rule-Based Pre-Filter</b> (&lt; 5 мс: чорні списки, ліміти, жорсткі правила); (3) <b>Feature Store</b> (Redis + Graph DB: "
        "історія чеків, частота операцій, графовий ризик отримувача); (4) <b>AI Fraud Scoring Engine</b> (XGBoost + TreeSHAP); "
        "(5) <b>Decision Orchestrator (DP-1)</b> (двовимірна матриця score × confidence + Override + Circuit Breaker &gt; 60 мс); "
        "(6) <b>Case Management UI (DP-2)</b> для фрод-аналітика; (7) <b>Audit &amp; Notification Service (DP-3)</b> (2FA Push/FaceID, Data Lake, Kafka DLQ).",
        st["body"]
    ))

    story.append(p("3. Повний сценарій роботи (від дії користувача до результату — UC-1)", st["h2"]))
    story.append(p(
        "Клієнт ініціює нічний переказ 25 000 грн (02:00) з нового пристрою → API Gateway перевіряє JWT → Rule Pre-Filter "
        "пропускає (немає в чорному списку) → Feature Store додає контекст (чековий відхил +29.4x, graph=0.38) → "
        "AI Scoring Engine видає fraud_score = 0.4043 (Medium), conf = 0.854, тригери [amount_dev_anomaly, drop_network_link, device_mismatch] → "
        "Decision Orchestrator (DP-1) обирає <b>Step-Up 2FA</b> → Notification Service надсилає FaceID-запит → після підтвердження "
        "Core Banking виконує платіж, а Audit Store фіксує повний лог.",
        st["body"]
    ))

    story.append(p("4. Де рішення приймає ШІ, а де залишається контроль людини", st["h2"]))
    story.append(p(
        "• <b>Автоматика (ШІ + правила):</b> Auto-Approve (score &lt; 0.25, conf ≥ 0.80, без Override), Step-Up 2FA (0.25–0.70 або Override), "
        "Hard Decline (score ≥ 0.95 і conf ≥ 0.85, або жорстке правило Pre-Filter).<br/>"
        "• <b>Контроль людини (Human-in-the-Loop, DP-2):</b> фрод-аналітик розбирає «сіру зону» [0.70; 0.95) та випадки зниженої "
        "впевненості (0.50 ≤ conf &lt; 0.80) із використанням SHAP-пояснень. При збої/неповноті (conf &lt; 0.50 або &gt; 60 мс) спрацьовує Circuit Breaker.",
        st["body"]
    ))

    story.append(p("5. Головне обмеження поточного рішення та наступний крок розвитку", st["h2"]))
    story.append(p(
        "<b>Обмеження:</b> модель навчена на синтетичному датасеті (3 000 записів, 12 ознак замість 48) без пост-калібрування ймовірностей. "
        "<b>Наступний крок:</b> пілотний запуск у режимі <i>Shadow / Canary (DP-3)</i> на реальному банківському трафіку, збір вердиктів "
        "аналітиків (DP-2 → Data Lake), впровадження Isotonic Calibration та підключення повної GNN-моделі графа дроп-рахунків.",
        st["body"]
    ))

    story.append(PageBreak())

    # Part 2: Final integrated project
    story.append(p("Частина 2. Фінальний інтегрований проєкт (ПР-1 – ПР-8)", st["h1"]))

    story.append(p("1. Перевірка узгодженості системи та виправлені суперечності", st["h2"]))
    cons_data = [
        [p("<b>Аспект</b>", st["tbl_b"]), p("<b>Джерело</b>", st["tbl_b"]), p("<b>Рішення в ПР-8 та виправлення суперечностей</b>", st["tbl_b"])],
        [p("Сценарії (UC)", st["tbl"]), p("ПР-3, ПР-4", st["tbl"]),
         p("Усунуто розбіжність доменів (ПР-1/2 <i>SmartStore AI</i> vs ПР-3 <i>NeoAssist AI</i>): закріплено єдину систему <b>AI FinTech Anti-Fraud System</b> (UC-1..UC-3 + DP-05, DP-06, DP-08).", st["tbl"])],
        [p("Дані та якість", st["tbl"]), p("ПР-2, CSV", st["tbl"]),
         p("Усі типи даних ПР-2 (числові, часові ряди, категоріальні, графові) і захист від Missing Data, Duplicates та Latency/Drift реалізовані в Feature Store та AIFraudScoringEngine.", st["tbl"])],
        [p("Точки рішень (DP)", st["tbl"]), p("ПР-3, ПР-4", st["tbl"]),
         p("DecisionOrchestrator реалізує DP-1 (маршрутизація), DP-2 (аналітик), DP-3 (MLOps ворота) та зв'язки з DP-05 (ліміти), DP-06 (2FA), DP-08 (довіра до пристрою).", st["tbl"])],
        [p("Компонент ШІ та прототип", st["tbl"]), p("ПР-5, ПР-6, ПР-7", st["tbl"]),
         p("Модульний код <b>src/fraud_engine.py</b> оновив базовий ноутбук ПР-6: впроваджено пороги <b>0.25 / 0.95</b>, Override (graph ≥ 0.70, geo &gt; 500), ентропійну впевненість і Circuit Breaker.", st["tbl"])],
    ]
    cons_tbl = Table(cons_data, colWidths=[30 * mm, 26 * mm, 124 * mm])
    cons_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(cons_tbl)
    story.append(Spacer(1, 6))

    story.append(p("2. Фінальна архітектурна схема (Користувачі → Компоненти → Дані → ШІ → Рішення → Результат)", st["h2"]))
    diag_path = ROOT / "docs" / "architecture_diagram.png"
    story.append(Image(str(diag_path), width=178 * mm, height=104 * mm))
    story.append(Spacer(1, 6))

    story.append(p("3. Результати тестування оновленого прототипу (Test Set N=750 та 12 стрес-сценаріїв)", st["h2"]))
    kpi_tbl = Table(
        [[
            p(f"<b>ROC-AUC</b><br/><font size=12 color='#1d4ed8'><b>{metrics['roc_auc']}</b></font><br/>(ціль &gt; 0.94)", st["tbl"]),
            p(f"<b>Recall (поріг 0.50)</b><br/><font size=12 color='#1d4ed8'><b>{metrics['recall_050']*100:.2f}%</b></font><br/>(PR-AUC {metrics['pr_auc']})", st["tbl"]),
            p(f"<b>Hard Decline FPR</b><br/><font size=12 color='#15803d'><b>{metrics['pr8_hard_decline_fpr_pct']}%</b></font><br/>(було {metrics['pr6_hard_decline_fpr_pct']}%, ціль &lt;0.5%)", st["tbl"]),
            p(f"<b>Стрес-тести ПР-8</b><br/><font size=12 color='#15803d'><b>{metrics['stress_tests_passed']}/{metrics['stress_tests_total']} (100%)</b></font><br/>(затримка {metrics['avg_latency_ms']} мс)", st["tbl"]),
        ]],
        colWidths=[45 * mm, 45 * mm, 45 * mm, 45 * mm],
    )
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (1, 0), BLUE_BG),
        ("BACKGROUND", (2, 0), (3, 0), GREEN_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 6))

    chart_path = ROOT / "results" / "pr8_evaluation_charts.png"
    story.append(Image(str(chart_path), width=175 * mm, height=67 * mm))
    story.append(Spacer(1, 4))

    story.append(p("4. Обмеження та напрями подальшого розвитку", st["h2"]))
    story.append(p(
        "• <b>Обмеження (Limitations):</b> (1) навчання на синтетичному наборі (3 000 записів, 12 ознак із 48 запланованих); "
        "(2) відсутність пост-калібрування сирих ймовірностей XGBoost; (3) залежність від доступності Feature Store (при ≥ 4 пропусках "
        "спрацьовує Fallback, збільшуючи навантаження на 2FA/аналітиків).<br/>"
        "• <b>Подальший розвиток (Future Development):</b> (1) пілот у режимі Shadow / Canary (DP-3) на реальному трафіку банку; "
        "(2) впровадження Isotonic Calibration та повної GNN-моделі графа дроп-мереж; (3) замкнений цикл донавчання DP-2 → DP-3 "
        "для виявлення низькочекової соціальної інженерії.",
        st["body"]
    ))

    doc.build(story)
    print("Generated PDF:", OUT_PDF)


if __name__ == "__main__":
    main()
