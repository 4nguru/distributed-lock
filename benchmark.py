import time
import uuid
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
import psycopg2
from psycopg2 import pool
import redis

# --- Configuration Constants ---
DB_CONFIG = {
    "host": "localhost",
    "database": "bench_db",
    "user": "bench_user",
    "password": "bench_password",
    "port": 5433
}
REDIS_HOST = "localhost"
REDIS_PORT = 6379
LOCK_KEY = "lock:account:101"
ACCOUNT_ID = 101
INITIAL_BALANCE = 10000

# --- Shared Connection Pools ---
# Creating a thread-safe connection pool for PostgreSQL
postgres_pool = pool.ThreadedConnectionPool(1, 60, **DB_CONFIG)
redis_client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

# --- Database & Schema Setup ---
def setup_database():
    conn = psycopg2.connect(**DB_CONFIG)
    cursor = conn.cursor()
    cursor.execute("""
                   CREATE TABLE IF NOT EXISTS accounts (
                                                           account_id INT PRIMARY KEY,
                                                           balance INT
                   );
                   """)
    conn.commit()
    cursor.close()
    conn.close()

def reset_account_state():
    conn = psycopg2.connect(**DB_CONFIG)
    cursor = conn.cursor()
    cursor.execute("""
                   INSERT INTO accounts (account_id, balance)
                   VALUES (%s, %s)
                   ON CONFLICT (account_id) DO UPDATE SET balance = EXCLUDED.balance;
                   """, (ACCOUNT_ID, INITIAL_BALANCE))
    conn.commit()
    cursor.close()
    conn.close()
    # Ensure any residual lock is cleared out from previous runs
    redis_client.delete(LOCK_KEY)

# --- Distributed Lock Mechanics ---
def acquire_lock(lock_key, lease_time_ms=5000, timeout_ms=15000):
    lock_value = str(uuid.uuid4())
    start_time = time.time()
    attempt = 0
    base_backoff = 0.002  # 2ms base sleep to keep it highly responsive

    while (time.time() - start_time) * 1000 < timeout_ms:
        attempt += 1
        if redis_client.set(lock_key, lock_value, nx=True, px=lease_time_ms):
            return lock_value

        # Exponential backoff + jitter
        sleep_time = min(0.05, base_backoff * (2 ** attempt)) + random.uniform(0, 0.005)
        time.sleep(sleep_time)

    raise TimeoutError("Lock acquisition timed out!")

def release_lock(lock_key, lock_value):
    lua_release = """
    if redis.call('get', KEYS[1]) == ARGV[1] then
        return redis.call('del', KEYS[1])
    else
        return 0
    end
    """
    redis_client.eval(lua_release, 1, lock_key, lock_value)

# --- Core Worker Task ---
def worker_task(worker_id):
    metrics = {
        "worker_id": worker_id,
        "lock_time_ms": 0.0,
        "db_time_ms": 0.0,
        "total_time_ms": 0.0,
        "success": False
    }

    overall_start = time.time()
    lock_token = None

    try:
        # Phase 1: Lock Acquisition
        lock_start = time.time()
        lock_token = acquire_lock(LOCK_KEY)
        metrics["lock_time_ms"] = (time.time() - lock_start) * 1000

        # Phase 2: Critical Section (Database Query & Update)
        db_start = time.time()
        conn = postgres_pool.getconn()
        cursor = conn.cursor()

        # Read current balance
        cursor.execute("SELECT balance FROM accounts WHERE account_id = %s;", (ACCOUNT_ID,))
        balance = cursor.fetchone()[0]

        # Deduct transaction value
        new_balance = balance - 10
        cursor.execute("UPDATE accounts SET balance = %s WHERE account_id = %s;", (new_balance, ACCOUNT_ID))
        conn.commit()

        cursor.close()
        postgres_pool.putconn(conn)
        metrics["db_time_ms"] = (time.time() - db_start) * 1000
        metrics["success"] = True

    except Exception as e:
        print(f"Worker {worker_id} encountered an error: {e}")
    finally:
        # Phase 3: Cleanup / Unlock
        if lock_token:
            release_lock(LOCK_KEY, lock_token)
        metrics["total_time_ms"] = (time.time() - overall_start) * 1000

    return metrics

# --- Orchestrate Experiment Variables ---
def run_benchmark_suite():
    setup_database()
    thread_scenarios = [10, 20, 30, 40, 50]

    print("=========================================================")
    print("Starting Pessimistic Distributed Locking Experiment Suite")
    print("=========================================================\n")

    for concurrency_level in thread_scenarios:
        reset_account_state()
        print(f"--> Running benchmark with {concurrency_level} concurrent threads...")

        start_wall_time = time.time()
        results = []

        with ThreadPoolExecutor(max_workers=concurrency_level) as executor:
            futures = [executor.submit(worker_task, i) for i in range(concurrency_level)]
            for future in as_completed(futures):
                results.append(future.result())

        total_wall_time_ms = (time.time() - start_wall_time) * 1000

        # Gather metrics summary
        avg_lock_time = sum(r["lock_time_ms"] for r in results) / len(results)
        avg_db_time = sum(r["db_time_ms"] for r in results) / len(results)
        max_total_latency = max(r["total_time_ms"] for r in results)
        throughput = concurrency_level / (total_wall_time_ms / 1000)

        print(f"    Total Suite Run-time: {total_wall_time_ms:.2f} ms")
        print(f"    Calculated Throughput: {throughput:.2f} operations/sec")
        print(f"    Avg Lock Wait Time   : {avg_lock_time:.2f} ms")
        print(f"    Avg DB Transaction   : {avg_db_time:.2f} ms")
        print(f"    Max Tail Latency     : {max_total_latency:.2f} ms")
        print("-" * 50)

    # Validate final balance sanity check
    conn = postgres_pool.getconn()
    cursor = conn.cursor()
    cursor.execute("SELECT balance FROM accounts WHERE account_id = %s;", (ACCOUNT_ID,))
    final_balance = cursor.fetchone()[0]
    print(f"\nSanity Check: Final Account Balance is {final_balance} (Expected {INITIAL_BALANCE - sum(thread_scenarios)}).")
    cursor.close()
    postgres_pool.putconn(conn)

if __name__ == "__main__":
    run_benchmark_suite()