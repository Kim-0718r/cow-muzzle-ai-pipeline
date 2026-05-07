from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


class Database:
    def __init__(self, database_url: str) -> None:
        self.pool = ConnectionPool(database_url, open=False)

    def open(self) -> None:
        self.pool.open()

    def close(self) -> None:
        self.pool.close()

    def fetch_cows_by_ids(self, cow_ids: list[int]) -> dict[int, dict]:
        if not cow_ids:
            return {}
        with self.pool.connection() as conn:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    SELECT cow_id, cow_code, breed, birth_date, owner_name
                    FROM cows
                    WHERE cow_id = ANY(%s)
                    """,
                    (cow_ids,),
                )
                rows = cur.fetchall()
        return {int(row["cow_id"]): row for row in rows}

    def insert_identification_log(
        self,
        request_image_path: str,
        crop_path: str,
        top_cow_id: int | None,
        top_score: float | None,
    ) -> None:
        with self.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO identification_logs (
                        request_image_path, crop_path, top_cow_id, top_score
                    )
                    VALUES (%s, %s, %s, %s)
                    """,
                    (request_image_path, crop_path, top_cow_id, top_score),
                )
