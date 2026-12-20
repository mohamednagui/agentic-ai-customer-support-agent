from main import run_with_retries, is_temporary_error


attempts = 0


def unreliable_operation():
    global attempts
    attempts += 1

    print(f"Attempt {attempts}")

    if attempts < 3:
        raise TimeoutError("Simulated temporary timeout")

    return "SUCCESS"


def test_retry_system():
    global attempts
    attempts = 0

    result = run_with_retries(
        unreliable_operation,
        provider="TEST",
        stage="retry_test",
        max_attempts=3
    )

    assert result == "SUCCESS"
    assert attempts == 3

    print("\nPASS: Retry system works correctly.")
    print(f"Total attempts: {attempts}")


def test_error_detection():
    assert is_temporary_error(
        TimeoutError("Temporary timeout")
    )

    print("PASS: Temporary error detection works.")


if __name__ == "__main__":
    test_error_detection()
    test_retry_system()