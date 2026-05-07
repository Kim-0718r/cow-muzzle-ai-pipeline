CREATE TABLE IF NOT EXISTS cows (
    cow_id BIGINT PRIMARY KEY,
    cow_code VARCHAR(64) NOT NULL UNIQUE,
    breed VARCHAR(64),
    birth_date DATE,
    owner_name VARCHAR(100),
    created_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS cow_images (
    image_id BIGSERIAL PRIMARY KEY,
    cow_id BIGINT NOT NULL REFERENCES cows(cow_id),
    image_path TEXT NOT NULL,
    crop_path TEXT,
    created_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS identification_logs (
    log_id BIGSERIAL PRIMARY KEY,
    request_image_path TEXT NOT NULL,
    crop_path TEXT,
    top_cow_id BIGINT REFERENCES cows(cow_id),
    top_score DOUBLE PRECISION,
    created_at TIMESTAMP DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_cow_images_cow_id ON cow_images(cow_id);
CREATE INDEX IF NOT EXISTS idx_identification_logs_top_cow_id
    ON identification_logs(top_cow_id);
