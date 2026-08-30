from datetime import datetime
from sqlalchemy import Column, Integer, Float, String, DateTime, ForeignKey, Text
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

class Machine(Base):
    __tablename__ = "machines"

    id = Column(Integer, primary_key=True, autoincrement=True)
    machine_id = Column(String(50), unique=True, nullable=False, index=True)
    machine_type = Column(String(100), nullable=False)
    manufacturer = Column(String(100), nullable=False)
    installation_date = Column(DateTime, nullable=False)
    machine_age = Column(Float, nullable=False)  # in years
    operating_hours = Column(Float, nullable=False)
    location = Column(String(100), nullable=False)
    status = Column(String(50), nullable=False, default="Active")

    sensor_readings = relationship("SensorReading", back_populates="machine", cascade="all, delete-orphan")
    failures = relationship("FailureRecord", back_populates="machine", cascade="all, delete-orphan")
    maintenance_records = relationship("MaintenanceRecord", back_populates="machine", cascade="all, delete-orphan")
    technician_reports = relationship("TechnicianReport", back_populates="machine", cascade="all, delete-orphan")
    predictions = relationship("PredictionRecord", back_populates="machine", cascade="all, delete-orphan")
    anomalies = relationship("AnomalyRecord", back_populates="machine", cascade="all, delete-orphan")

class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    machine_id = Column(String(50), ForeignKey("machines.machine_id"), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False, index=True)
    temperature = Column(Float, nullable=True)
    vibration = Column(Float, nullable=True)
    pressure = Column(Float, nullable=True)
    voltage = Column(Float, nullable=True)
    current = Column(Float, nullable=True)
    rpm = Column(Float, nullable=True)
    power_consumption = Column(Float, nullable=True)
    humidity = Column(Float, nullable=True)
    operating_hours = Column(Float, nullable=False)
    tool_wear = Column(Float, nullable=True)

    machine = relationship("Machine", back_populates="sensor_readings")

class FailureRecord(Base):
    __tablename__ = "failures"

    id = Column(Integer, primary_key=True, autoincrement=True)
    machine_id = Column(String(50), ForeignKey("machines.machine_id"), nullable=False, index=True)
    failure_date = Column(DateTime, nullable=False)
    failure_type = Column(String(100), nullable=False)
    failure_severity = Column(String(50), nullable=False)
    description = Column(Text, nullable=True)

    machine = relationship("Machine", back_populates="failures")

class MaintenanceRecord(Base):
    __tablename__ = "maintenance"

    id = Column(Integer, primary_key=True, autoincrement=True)
    machine_id = Column(String(50), ForeignKey("machines.machine_id"), nullable=False, index=True)
    maintenance_date = Column(DateTime, nullable=False)
    maintenance_type = Column(String(100), nullable=False)
    cost = Column(Float, nullable=False)
    downtime_hours = Column(Float, nullable=False)
    technician = Column(String(100), nullable=False)
    component_replaced = Column(String(100), nullable=True)
    maintenance_description = Column(Text, nullable=True)

    machine = relationship("Machine", back_populates="maintenance_records")

class TechnicianReport(Base):
    __tablename__ = "technician_reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    machine_id = Column(String(50), ForeignKey("machines.machine_id"), nullable=False, index=True)
    report_date = Column(DateTime, nullable=False)
    report_text = Column(Text, nullable=False)
    issue_type = Column(String(100), nullable=False)

    machine = relationship("Machine", back_populates="technician_reports")

class PredictionRecord(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    machine_id = Column(String(50), ForeignKey("machines.machine_id"), nullable=False, index=True)
    model_name = Column(String(100), nullable=False)
    failure_probability = Column(Float, nullable=False)
    predicted_class = Column(String(100), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    machine = relationship("Machine", back_populates="predictions")

class AnomalyRecord(Base):
    __tablename__ = "anomalies"

    id = Column(Integer, primary_key=True, autoincrement=True)
    machine_id = Column(String(50), ForeignKey("machines.machine_id"), nullable=False, index=True)
    timestamp = Column(DateTime, nullable=False)
    anomaly_score = Column(Float, nullable=False)
    anomaly_status = Column(String(50), nullable=False)
    affected_sensor = Column(String(100), nullable=True)

    machine = relationship("Machine", back_populates="anomalies")
