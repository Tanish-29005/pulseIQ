import asyncio
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pulseiq.demo")


async def run_demo():
    """End-to-end demo: generate data → detect anomaly → analyse root causes."""
    from app.db.session import AsyncSessionLocal, init_db
    from app.db.database import DataSource, KPI, KPIDataPoint
    from app.workers.analysis_worker import run_kpi_analysis, recompute_kpi_baseline

    await init_db()
    logger.info("🚀 Starting PulseIQ Demo")

    async with AsyncSessionLocal() as db:
        # ─── Step 1: Create a data source ───────────────────
        source = DataSource(
            name="ecommerce-demo",
            source_type="csv",
            connection_config={"path": "demo_data.csv"},
            schema_mapping={"revenue": "value"},
        )
        db.add(source)
        await db.flush()

        # ─── Step 2: Register KPI ────────────────────────────
        kpi = KPI(
            data_source_id=source.id,
            name="daily_revenue",
            display_name="Daily Revenue",
            unit="INR",
            aggregation="sum",
            dimensions=["geography", "device", "payment_method", "traffic_source"],
        )
        db.add(kpi)
        await db.flush()

        logger.info(f"✅ KPI registered: {kpi.id}")

        # ─── Step 3: Seed 90 days of normal historical data ──
        logger.info("📊 Seeding 90 days of historical data...")
        np.random.seed(42)

        base_date = datetime.utcnow() - timedelta(days=91)
        n_historical = 90 * 200  # 200 transactions/day

        geos = np.random.choice(["Mumbai", "Delhi", "Bangalore", "Chennai"], n_historical, p=[0.35, 0.30, 0.25, 0.10])
        devices = np.random.choice(["Android", "iOS", "Web"], n_historical, p=[0.50, 0.30, 0.20])
        payments = np.random.choice(["UPI", "Card", "NetBanking", "Wallet"], n_historical, p=[0.45, 0.30, 0.15, 0.10])
        traffic = np.random.choice(["Organic", "Instagram", "Google", "Email"], n_historical, p=[0.30, 0.25, 0.30, 0.15])

        for i in range(n_historical):
            day_offset = i // 200
            ts = base_date + timedelta(days=day_offset, hours=np.random.randint(0, 23), minutes=np.random.randint(0, 59))
            # Add slight weekly seasonality: weekend dip
            weekend_factor = 0.85 if ts.weekday() >= 5 else 1.0
            value = np.random.normal(500, 60) * weekend_factor
            value = max(50, value)  # floor at 50

            point = KPIDataPoint(
                kpi_id=kpi.id,
                timestamp=ts,
                value=value,
                dimensions={
                    "geography": str(geos[i]),
                    "device": str(devices[i]),
                    "payment_method": str(payments[i]),
                    "traffic_source": str(traffic[i]),
                },
            )
            db.add(point)

        await db.flush()
        logger.info(f"✅ Seeded {n_historical} historical data points")

        # ─── Step 4: Seed ANOMALOUS current period ────────────
        # Simulate: UPI payment gateway failure affecting Mumbai Android users
        logger.info("🔴 Injecting anomaly: UPI failure affecting Mumbai Android users...")
        n_current = 200
        period_start = datetime.utcnow() - timedelta(hours=24)

        geos_c = np.random.choice(["Mumbai", "Delhi", "Bangalore", "Chennai"], n_current, p=[0.35, 0.30, 0.25, 0.10])
        devices_c = np.random.choice(["Android", "iOS", "Web"], n_current, p=[0.50, 0.30, 0.20])
        payments_c = np.random.choice(["UPI", "Card", "NetBanking", "Wallet"], n_current, p=[0.45, 0.30, 0.15, 0.10])
        traffic_c = np.random.choice(["Organic", "Instagram", "Google", "Email"], n_current, p=[0.30, 0.25, 0.30, 0.15])

        for i in range(n_current):
            ts = period_start + timedelta(hours=np.random.uniform(0, 23))
            value = np.random.normal(500, 60)

            # Inject root cause: Mumbai + Android + UPI drops 75%
            is_affected = (
                str(geos_c[i]) == "Mumbai" and
                str(devices_c[i]) == "Android" and
                str(payments_c[i]) == "UPI"
            )
            if is_affected:
                value *= 0.25  # 75% revenue loss for this segment

            value = max(10, value)

            point = KPIDataPoint(
                kpi_id=kpi.id,
                timestamp=ts,
                value=value,
                dimensions={
                    "geography": str(geos_c[i]),
                    "device": str(devices_c[i]),
                    "payment_method": str(payments_c[i]),
                    "traffic_source": str(traffic_c[i]),
                },
            )
            db.add(point)

        await db.commit()
        logger.info(f"✅ Injected {n_current} current period data points with anomaly")

        kpi_id = kpi.id

    # ─── Step 5: Recompute baseline ─────────────────────────
    logger.info("📐 Computing baseline statistics...")
    await recompute_kpi_baseline(kpi_id)

    # ─── Step 6: Run analysis pipeline ──────────────────────
    logger.info("🔍 Running anomaly detection + root cause analysis...")
    await run_kpi_analysis(kpi_id)

    # ─── Step 7: Display results ─────────────────────────────
    from app.db.session import AsyncSessionLocal
    from app.db.database import Anomaly, RootCause, Alert
    from sqlalchemy import select, desc

    async with AsyncSessionLocal() as db:
        anomaly_result = await db.execute(
            select(Anomaly).where(Anomaly.kpi_id == kpi_id).order_by(desc(Anomaly.detected_at)).limit(1)
        )
        anomaly = anomaly_result.scalar_one_or_none()

        if not anomaly:
            logger.warning("No anomaly detected in demo. Try increasing the anomaly magnitude.")
            return

        print("\n" + "="*70)
        print("  🚨  PULSEIQ ANOMALY DETECTED")
        print("="*70)
        print(f"  KPI:            Daily Revenue")
        print(f"  Observed:       ₹{anomaly.observed_value:,.0f}")
        print(f"  Expected:       ₹{anomaly.expected_value:,.0f}")
        print(f"  Deviation:      {anomaly.deviation_pct:+.1f}%")
        print(f"  Z-Score:        {anomaly.z_score:.2f}σ")
        print(f"  Direction:      {anomaly.direction.value.upper()}")
        print(f"  Detection:      {anomaly.detection_method}")
        print(f"  Anomaly Score:  {anomaly.anomaly_score:.2f}/1.0")

        # Root causes
        rc_result = await db.execute(
            select(RootCause)
            .where(RootCause.anomaly_id == anomaly.id)
            .order_by(RootCause.rank)
        )
        root_causes = rc_result.scalars().all()

        if root_causes:
            print(f"\n  📊 ROOT CAUSE RANKING ({len(root_causes)} causes identified)")
            print("  " + "-"*66)
            for rc in root_causes:
                multi = " [multi-dim]" if rc.contribution_pct and rc.segment_combination and len(rc.segment_combination) > 1 else ""
                print(f"  #{rc.rank}  {rc.dimension} = '{rc.dimension_value}'{multi}")
                print(f"      Contribution: {rc.contribution_pct:.1f}% | "
                      f"Confidence: {rc.confidence_score:.0%} | "
                      f"Segment Δ: {rc.segment_deviation_pct:+.1f}%")
                print(f"      Segment size: {rc.segment_size_pct:.1f}% of volume")

        # Alert
        alert_result = await db.execute(
            select(Alert).where(Alert.anomaly_id == anomaly.id).limit(1)
        )
        alert = alert_result.scalar_one_or_none()
        if alert:
            print(f"\n  🔔 ALERT: [{alert.severity.value.upper()}] {alert.title}")
            if alert.summary:
                print(f"  📝 Summary: {alert.summary}")

        print("\n" + "="*70)
        print("  ✅  PulseIQ analysis complete. Check /docs for full API.")
        print("="*70 + "\n")


if __name__ == "__main__":
    asyncio.run(run_demo())