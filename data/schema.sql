-- PostgreSQL schema for NEETRankAI

CREATE TABLE IF NOT EXISTS colleges (
    id SERIAL PRIMARY KEY,
    college_name TEXT NOT NULL,
    state VARCHAR(100) NOT NULL,
    city VARCHAR(100),
    ownership VARCHAR(50),
    annual_fees NUMERIC(12,2),
    hostel_available BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS cutoffs (
    id BIGSERIAL PRIMARY KEY,
    year INT NOT NULL,
    category VARCHAR(10) NOT NULL,
    quota VARCHAR(10) NOT NULL,
    course VARCHAR(20) NOT NULL,
    closing_rank INT NOT NULL,
    college_id INT NOT NULL REFERENCES colleges(id),
    source VARCHAR(30) NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id BIGSERIAL PRIMARY KEY,
    full_name TEXT,
    email TEXT UNIQUE,
    state VARCHAR(100),
    category VARCHAR(10),
    budget_lakh NUMERIC(6,2),
    interest VARCHAR(30),
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cutoffs_core
ON cutoffs (year, category, quota, course, closing_rank);

CREATE INDEX IF NOT EXISTS idx_colleges_state
ON colleges (state);
