import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
from typing import Dict, List, Tuple

from src.utils.config import (
    RANDOM_SEED, DEFAULT_MACHINE_COUNT, DEFAULT_OBSERVATION_COUNT,
    RAW_DATA_DIR, IMAGES_DIR, MACHINE_TYPES, FAILURE_TYPES,
    NLP_ISSUE_CATEGORIES, CV_CLASSES
)
from src.utils.logger import get_logger
from database.database import init_db, SessionLocal
from database.models import Machine, SensorReading, FailureRecord, MaintenanceRecord, TechnicianReport

logger = get_logger("DataGenerator")

class IndustrialDataGenerator:
    """Reproducible synthetic industrial dataset generator."""

    def __init__(self, seed: int = RANDOM_SEED, machine_count: int = DEFAULT_MACHINE_COUNT, observation_count: int = DEFAULT_OBSERVATION_COUNT):
        self.seed = seed
        self.machine_count = machine_count
        self.observation_count = observation_count
        self.set_seed()

    def set_seed(self):
        random.seed(self.seed)
        np.random.seed(self.seed)

    def generate_machines(self) -> pd.DataFrame:
        """Generates machine metadata."""
        logger.info(f"Generating metadata for {self.machine_count} machines...")
        manufacturers = ["Siemens", "Bosch Rexroth", "Haas Automation", "Kuka Robotics", "ABB Industrial", "Fanuc"]
        locations = ["Plant Alpha - Section A", "Plant Alpha - Section B", "Plant Beta - Line 1", "Plant Beta - Line 2", "Plant Gamma"]
        
        machines = []
        base_date = datetime(2022, 1, 1)

        for i in range(1, self.machine_count + 1):
            m_id = f"M-{i:03d}"
            m_type = random.choice(MACHINE_TYPES)
            manuf = random.choice(manufacturers)
            install_days = random.randint(100, 1500)
            install_date = base_date + timedelta(days=random.randint(0, 365))
            age_years = round(install_days / 365.0, 2)
            op_hours = round(install_days * random.uniform(12.0, 20.0), 1)
            loc = random.choice(locations)
            status = random.choice(["Active", "Active", "Active", "Maintenance Required", "Under Inspection"])

            machines.append({
                "machine_id": m_id,
                "machine_type": m_type,
                "manufacturer": manuf,
                "installation_date": install_date.strftime("%Y-%m-%d"),
                "machine_age": age_years,
                "operating_hours": op_hours,
                "location": loc,
                "status": status
            })

        return pd.DataFrame(machines)

    def generate_sensor_and_failure_data(self, machines_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Generates sensor readings, failures, maintenance logs, and technician reports."""
        logger.info(f"Generating ~{self.observation_count} sensor observations across {self.machine_count} machines...")
        
        records_per_machine = self.observation_count // self.machine_count
        start_time = datetime(2025, 1, 1, 0, 0, 0)
        
        sensor_list = []
        failure_list = []
        maintenance_list = []
        technician_reports = []

        technicians = ["Tech J. Smith", "Tech A. Vance", "Tech R. Miller", "Tech H. Kowalski", "Tech M. Chen"]
        components = ["Bearing", "Spindle Motor", "Hydraulic Valve", "Cooling Pump", "Gearbox", "Drive Belt", "Seal"]

        report_templates = {
            "Mechanical": [
                "Abnormal vibration noticed in {component}. Bearing noise level elevated.",
                "{component} exhibiting mechanical wear and excessive play.",
                "Unusual knocking sound near {component}. Shaft misalignment suspected."
            ],
            "Electrical": [
                "Voltage spike recorded on drive unit. Transient surge observed.",
                "High current draw from main motor winding. Check electrical isolation.",
                "Intermittent sensor connection error reported on main control unit."
            ],
            "Thermal": [
                "High operating temperature warning triggered on spindle unit.",
                "Thermal runaway risk detected. Cooling radiator line checked for blockage.",
                "Overheating observed during high load cycle. Temperature exceeded threshold."
            ],
            "Hydraulic": [
                "Hydraulic pressure fluctuation recorded. Valve seal leakage possible.",
                "Low hydraulic fluid pressure signal. Pump cavitation detected.",
                "Hydraulic hose degradation observed during routine check."
            ],
            "Lubrication": [
                "Lubricant oil level low. Recommended oil top-up and filter replacement.",
                "Oil contamination detected in reservoir. High particle count.",
                "Grease point dry. Bearing lubrication applied during service."
            ],
            "Safety": [
                "Emergency stop button trip logged. Intermittent circuit test.",
                "Safety guard sensor trigger during tool change.",
                "Acoustic acoustic safety alarm triggered by excessive resonance."
            ],
            "Routine": [
                "Routine quarterly preventative maintenance completed successfully.",
                "Scheduled filter swap and calibration check verified.",
                "Standard inspection completed. All operating parameters nominal."
            ]
        }

        for idx, row in machines_df.iterrows():
            m_id = row["machine_id"]
            m_type = row["machine_type"]
            current_op_hours = row["operating_hours"] - (records_per_machine * 2.0)
            
            # Baseline machine specific factors
            temp_base = random.uniform(45.0, 65.0)
            vib_base = random.uniform(1.0, 2.5)
            press_base = random.uniform(2.5, 4.0)
            volt_base = 220.0
            rpm_base = random.uniform(1500, 2500)
            
            tool_wear = random.uniform(0.0, 50.0)
            degradation_trend = 0.0

            for i in range(records_per_machine):
                timestamp = start_time + timedelta(hours=i*2, minutes=random.randint(0, 10))
                current_op_hours += round(random.uniform(1.5, 2.5), 2)
                tool_wear += random.uniform(0.01, 0.08)
                
                # Check for failure trigger pattern (cumulative degradation)
                degradation_trend += random.uniform(0.001, 0.01)
                
                # Introduce realistic sensor values
                temp = temp_base + (degradation_trend * 12.0) + np.random.normal(0, 2.0)
                vib = vib_base + (degradation_trend * 1.5) + np.random.normal(0, 0.3)
                press = press_base + (degradation_trend * 0.4) + np.random.normal(0, 0.2)
                volt = volt_base + np.random.normal(0, 3.0)
                curr = 12.0 + (temp / 10.0) + np.random.normal(0, 1.0)
                rpm = rpm_base - (vib * 20.0) + np.random.normal(0, 15.0)
                power = (volt * curr / 1000.0) * random.uniform(0.85, 0.95)
                humidity = random.uniform(40.0, 60.0) + np.random.normal(0, 2.0)

                # Correlated Failure Trigger
                is_failure = False
                failure_type = "No Failure"
                severity = "Low"

                if temp > 88.0 or vib > 6.2 or tool_wear > 180.0 or random.random() < 0.002:
                    is_failure = True
                    if temp > 88.0:
                        failure_type = "Overheating"
                        severity = "Critical" if temp > 100.0 else "High"
                    elif tool_wear > 180.0:
                        failure_type = "Tool Wear"
                        severity = "High"
                    elif vib > 6.2:
                        failure_type = "Mechanical Failure"
                        severity = "Critical" if vib > 7.5 else "High"
                    elif volt > 240.0 or volt < 205.0:
                        failure_type = "Power Failure"
                        severity = "Medium"
                    else:
                        failure_type = "Other"
                        severity = "Medium"

                    # Log Failure Record
                    failure_list.append({
                        "machine_id": m_id,
                        "failure_date": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        "failure_type": failure_type,
                        "failure_severity": severity,
                        "description": f"Failure event '{failure_type}' recorded at temperature {temp:.1f}°C, vibration {vib:.2f} mm/s."
                    })

                    # Generate follow-up Maintenance Record
                    maint_date = timestamp + timedelta(hours=random.randint(4, 24))
                    maint_cost = round(random.uniform(250.0, 3500.0), 2)
                    downtime = round(random.uniform(2.0, 36.0), 1)
                    tech = random.choice(technicians)
                    comp = random.choice(components)

                    maintenance_list.append({
                        "machine_id": m_id,
                        "maintenance_date": maint_date.strftime("%Y-%m-%d %H:%M:%S"),
                        "maintenance_type": "Corrective" if is_failure else "Preventative",
                        "cost": maint_cost,
                        "downtime_hours": downtime,
                        "technician": tech,
                        "component_replaced": comp,
                        "maintenance_description": f"Replaced {comp} following {failure_type} alert. Machine recalibrated."
                    })

                    # Generate Technician Report
                    issue_cat = "Thermal" if failure_type == "Overheating" else ("Mechanical" if failure_type in ["Tool Wear", "Mechanical Failure"] else "Electrical")
                    rep_template = random.choice(report_templates[issue_cat])
                    rep_text = rep_template.format(component=comp)

                    technician_reports.append({
                        "machine_id": m_id,
                        "report_date": maint_date.strftime("%Y-%m-%d %H:%M:%S"),
                        "report_text": f"Machine {m_id}: {rep_text}",
                        "issue_type": issue_cat
                    })

                    # Reset degradation after maintenance
                    degradation_trend = 0.0
                    tool_wear = random.uniform(5.0, 20.0)

                # Periodic routine maintenance (preventative)
                elif i > 0 and i % 150 == 0:
                    maint_date = timestamp
                    maintenance_list.append({
                        "machine_id": m_id,
                        "maintenance_date": maint_date.strftime("%Y-%m-%d %H:%M:%S"),
                        "maintenance_type": "Preventative",
                        "cost": round(random.uniform(100.0, 500.0), 2),
                        "downtime_hours": round(random.uniform(1.0, 4.0), 1),
                        "technician": random.choice(technicians),
                        "component_replaced": "Filter / Lubricant",
                        "maintenance_description": "Scheduled preventative service and lubrication."
                    })
                    technician_reports.append({
                        "machine_id": m_id,
                        "report_date": maint_date.strftime("%Y-%m-%d %H:%M:%S"),
                        "report_text": f"Machine {m_id}: " + random.choice(report_templates["Routine"]),
                        "issue_type": "Routine"
                    })

                sensor_list.append({
                    "machine_id": m_id,
                    "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "temperature": round(float(temp), 2),
                    "vibration": round(float(vib), 3),
                    "pressure": round(float(press), 2),
                    "voltage": round(float(volt), 1),
                    "current": round(float(curr), 2),
                    "rpm": round(float(rpm), 1),
                    "power_consumption": round(float(power), 2),
                    "humidity": round(float(humidity), 1),
                    "operating_hours": round(float(current_op_hours), 1),
                    "tool_wear": round(float(tool_wear), 2),
                    "failure": 1 if is_failure else 0,
                    "failure_type": failure_type
                })

        sensor_df = pd.DataFrame(sensor_list, columns=["machine_id", "timestamp", "temperature", "vibration", "pressure", "voltage", "current", "rpm", "power_consumption", "humidity", "operating_hours", "tool_wear", "failure", "failure_type"])
        failures_df = pd.DataFrame(failure_list, columns=["machine_id", "failure_date", "failure_type", "failure_severity", "description"])
        maintenance_df = pd.DataFrame(maintenance_list, columns=["machine_id", "maintenance_date", "maintenance_type", "cost", "downtime_hours", "technician", "component_replaced", "maintenance_description"])
        reports_df = pd.DataFrame(technician_reports, columns=["machine_id", "report_date", "report_text", "issue_type"])

        # Inject realistic noise & missing values (~1.5%)
        num_missing = int(len(sensor_df) * 0.015)
        for _ in range(num_missing):
            col = random.choice(["temperature", "vibration", "pressure", "humidity", "power_consumption"])
            row_idx = random.randint(0, len(sensor_df) - 1)
            sensor_df.loc[row_idx, col] = np.nan

        # Inject statistical outliers (~0.5%)
        num_outliers = int(len(sensor_df) * 0.005)
        for _ in range(num_outliers):
            col = random.choice(["temperature", "vibration", "pressure"])
            row_idx = random.randint(0, len(sensor_df) - 1)
            if col == "temperature":
                sensor_df.loc[row_idx, col] = round(random.uniform(150.0, 220.0), 1)
            elif col == "vibration":
                sensor_df.loc[row_idx, col] = round(random.uniform(15.0, 35.0), 2)
            elif col == "pressure":
                sensor_df.loc[row_idx, col] = round(random.uniform(12.0, 25.0), 2)

        # Inject duplicate rows (~0.3%)
        dup_rows = sensor_df.sample(n=int(len(sensor_df) * 0.003), random_state=self.seed)
        sensor_df = pd.concat([sensor_df, dup_rows], ignore_index=True)

        return sensor_df, failures_df, maintenance_df, reports_df

    def generate_synthetic_images(self, count_per_class: int = 15) -> pd.DataFrame:
        """Generates synthetic labeled machine component images for computer vision training/testing."""
        logger.info(f"Generating synthetic machine component images ({count_per_class} per class)...")
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        
        image_records = []
        img_id = 1

        for cls in CV_CLASSES:
            cls_dir = IMAGES_DIR / cls
            cls_dir.mkdir(parents=True, exist_ok=True)

            for i in range(count_per_class):
                # Create a base metallic texture image
                img = Image.new("RGB", (224, 224), color=(180, 185, 190))
                draw = ImageDraw.Draw(img)

                # Draw base metallic gradients/lines
                for y in range(0, 224, 8):
                    draw.line([(0, y), (224, y)], fill=(160, 165, 170), width=2)
                
                # Class specific synthetic artifacts
                if cls == "Normal":
                    # Clean metallic surface with slight highlights
                    draw.ellipse([(60, 60), (164, 164)], outline=(120, 125, 130), width=4)
                elif cls == "Corrosion":
                    # Rust/Corrosion brown-orange patches
                    for _ in range(12):
                        cx, cy = random.randint(20, 200), random.randint(20, 200)
                        rad = random.randint(15, 45)
                        draw.ellipse([(cx-rad, cy-rad), (cx+rad, cy+rad)], fill=(160, 80, 30), outline=(120, 50, 20))
                elif cls == "Crack":
                    # Dark jagged crack lines
                    points = [(random.randint(40, 60), random.randint(40, 60))]
                    for _ in range(5):
                        px = points[-1][0] + random.randint(20, 40)
                        py = points[-1][1] + random.randint(-15, 35)
                        points.append((px, py))
                    draw.line(points, fill=(20, 20, 20), width=4)
                elif cls == "Surface Damage":
                    # Scratches and gouges
                    for _ in range(8):
                        x1, y1 = random.randint(20, 200), random.randint(20, 200)
                        draw.line([(x1, y1), (x1+random.randint(20, 50), y1+random.randint(-10, 30))], fill=(70, 70, 70), width=3)
                elif cls == "Leak":
                    # Dark fluid stain
                    draw.polygon([(80, 100), (120, 70), (160, 110), (140, 170), (90, 150)], fill=(40, 60, 80))
                elif cls == "Component Damage":
                    # Missing chunk or severe deformation
                    draw.rectangle([(80, 80), (150, 150)], fill=(50, 50, 50), outline=(200, 0, 0), width=3)

                img_path = cls_dir / f"img_{img_id:04d}.png"
                img.save(img_path)

                m_id = f"M-{(img_id % self.machine_count) + 1:03d}"
                image_records.append({
                    "image_id": f"IMG-{img_id:04d}",
                    "machine_id": m_id,
                    "image_path": str(img_path),
                    "image_label": cls
                })
                img_id += 1

        return pd.DataFrame(image_records)

    def run(self) -> Dict[str, pd.DataFrame]:
        """Runs the complete data generation pipeline, exports CSVs, and seeds SQLite database."""
        logger.info("Starting IndustrialAI synthetic data generation process...")
        
        machines_df = self.generate_machines()
        sensor_df, failures_df, maintenance_df, reports_df = self.generate_sensor_and_failure_data(machines_df)
        images_df = self.generate_synthetic_images()

        # Save to CSV files in data/raw/
        machines_df.to_csv(RAW_DATA_DIR / "machines.csv", index=False)
        sensor_df.to_csv(RAW_DATA_DIR / "sensor_readings.csv", index=False)
        failures_df.to_csv(RAW_DATA_DIR / "failures.csv", index=False)
        maintenance_df.to_csv(RAW_DATA_DIR / "maintenance.csv", index=False)
        reports_df.to_csv(RAW_DATA_DIR / "technician_reports.csv", index=False)
        images_df.to_csv(RAW_DATA_DIR / "images.csv", index=False)
        logger.info(f"Raw CSV datasets saved to {RAW_DATA_DIR}")

        # Seed SQLite Database
        init_db()
        db = SessionLocal()
        try:
            logger.info("Seeding SQLite database with generated records...")
            # Seed Machines
            for _, row in machines_df.iterrows():
                db.add(Machine(
                    machine_id=row["machine_id"],
                    machine_type=row["machine_type"],
                    manufacturer=row["manufacturer"],
                    installation_date=datetime.strptime(row["installation_date"], "%Y-%m-%d"),
                    machine_age=float(row["machine_age"]),
                    operating_hours=float(row["operating_hours"]),
                    location=row["location"],
                    status=row["status"]
                ))
            db.commit()

            # Seed Failures
            for _, row in failures_df.iterrows():
                db.add(FailureRecord(
                    machine_id=row["machine_id"],
                    failure_date=datetime.strptime(row["failure_date"], "%Y-%m-%d %H:%M:%S"),
                    failure_type=row["failure_type"],
                    failure_severity=row["failure_severity"],
                    description=row["description"]
                ))
            db.commit()

            # Seed Maintenance
            for _, row in maintenance_df.iterrows():
                db.add(MaintenanceRecord(
                    machine_id=row["machine_id"],
                    maintenance_date=datetime.strptime(row["maintenance_date"], "%Y-%m-%d %H:%M:%S"),
                    maintenance_type=row["maintenance_type"],
                    cost=float(row["cost"]),
                    downtime_hours=float(row["downtime_hours"]),
                    technician=row["technician"],
                    component_replaced=row["component_replaced"],
                    maintenance_description=row["maintenance_description"]
                ))
            db.commit()

            # Seed Technician Reports
            for _, row in reports_df.iterrows():
                db.add(TechnicianReport(
                    machine_id=row["machine_id"],
                    report_date=datetime.strptime(row["report_date"], "%Y-%m-%d %H:%M:%S"),
                    report_text=row["report_text"],
                    issue_type=row["issue_type"]
                ))
            db.commit()
            logger.info("Database seeding complete!")
        except Exception as e:
            logger.error(f"Error seeding database: {e}")
            db.rollback()
        finally:
            db.close()

        return {
            "machines": machines_df,
            "sensor_readings": sensor_df,
            "failures": failures_df,
            "maintenance": maintenance_df,
            "technician_reports": reports_df,
            "images": images_df
        }

if __name__ == "__main__":
    generator = IndustrialDataGenerator()
    generator.run()
