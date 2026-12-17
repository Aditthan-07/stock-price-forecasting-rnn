"""Unit and HTTP API security tests for stock-price-forecasting-rnn."""

import http.client
import json
import socketserver
import threading
import urllib.parse

import numpy as np
import pandas as pd
import pytest

import app as web_app
import run_pipeline
from src.rnn_stock_model import (
    NumPyRNNPredictor,
    backtest_trading_strategy,
    build_model,
    calculate_regression_summary,
    create_sliding_windows,
    generate_trading_signal,
    load_and_preprocess_data,
    scale_features,
    split_data,
    train_model,
    walk_forward_rmse_summary,
)


def _make_sample_csv(tmp_path, rows: int = 40) -> str:
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")[::-1]
    base = np.linspace(100.0, 140.0, rows)
    df = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": base,
            "High": base + 2.0,
            "Low": base - 2.0,
            "Close": base + 0.5,
            "Adj Close": base + 0.5,
            "Volume": np.arange(1000, 1000 + rows * 10, 10),
        }
    )
    csv_path = tmp_path / "sample.csv"
    df.to_csv(csv_path, index=False)
    return str(csv_path)


def test_load_and_preprocess_data_sorts_and_slices_variant_a(tmp_path):
    csv_path = _make_sample_csv(tmp_path, rows=40)
    full_df = load_and_preprocess_data(csv_path, variant_a=False)
    half_df = load_and_preprocess_data(csv_path, variant_a=True)

    assert len(full_df) == 40
    assert len(half_df) == 20
    assert full_df["Date"].is_monotonic_increasing


def test_load_and_preprocess_data_validation(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_and_preprocess_data(str(tmp_path / "missing.csv"))

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"Date": ["2024-01-01"], "Close": [100.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Missing required column"):
        load_and_preprocess_data(str(bad_csv))


def test_scale_features_fits_only_on_training_split():
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": np.linspace(10.0, 29.0, 20),
            "High": np.linspace(11.0, 30.0, 20),
            "Low": np.linspace(9.0, 28.0, 20),
            "Close": np.linspace(10.0, 29.0, 20),
            "Volume": np.linspace(100.0, 290.0, 20),
        }
    )
    train_df, test_df = split_data(df, train_ratio=0.8)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    tr_x, tr_y, te_x, te_y, _, target_scaler = scale_features(train_df, test_df, cols)

    assert tr_x.shape == (16, 5)
    assert tr_y.shape == (16, 1)
    assert float(target_scaler.data_max_[0]) == pytest.approx(float(train_df["Close"].max()))
    assert float(te_y.max()) > 1.0
    assert te_x.shape == (4, 5)


def test_create_sliding_windows_shapes_and_guards():
    features = np.arange(50 * 5, dtype=np.float32).reshape(50, 5)
    target = np.arange(50, dtype=np.float32).reshape(50, 1)
    X, y = create_sliding_windows(features, target, window_size=10)

    assert tuple(X.shape) == (40, 10, 5)
    assert tuple(y.shape) == (40, 1)

    with pytest.raises(ValueError, match="positive integer"):
        create_sliding_windows(features, target, window_size=0)

    with pytest.raises(ValueError, match="Need more samples"):
        create_sliding_windows(features[:10], target[:10], window_size=10)


def test_numpy_predictor_and_build_model_train_loop():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 8, 5)).astype(np.float32)
    y = rng.normal(size=(24, 1)).astype(np.float32)
    np_model = NumPyRNNPredictor(input_dim=5, hidden_dim=12, dropout=0.1)
    t_losses, v_losses = train_model(
        np_model,
        (X[:18], y[:18]),
        (X[18:], y[18:]),
        epochs=3,
        lr=0.01,
        patience=2,
    )
    assert len(t_losses) == 3
    assert len(v_losses) == 3
    assert np.isfinite(np_model.forward(X[:2])).all()

    torch_model = build_model(input_dim=5, hidden_dim=16, num_layers=1, dropout=0.0, cell_type="GRU")
    assert hasattr(torch_model, "forward")


def test_backtest_handles_zero_prices_and_short_series():
    short = backtest_trading_strategy(np.array([100.0]), np.array([101.0]))
    assert short["total_trades"] == 0
    assert short["strategy_return_pct"] == 0.0

    zero_safe = backtest_trading_strategy(
        np.array([0.0, 100.0, 105.0]),
        np.array([10.0, 101.0, 108.0]),
    )
    assert np.isfinite(zero_safe["strategy_return_pct"])
    assert np.isfinite(zero_safe["sharpe_ratio"])


def test_generate_trading_signal_thresholds():
    assert generate_trading_signal(100.0, 101.0)["action"] == "BUY"
    assert generate_trading_signal(100.0, 99.0)["action"] == "SELL"
    assert generate_trading_signal(100.0, 100.1)["action"] == "HOLD"


@pytest.fixture()
def test_server(monkeypatch):
    class QuietHandler(web_app.StockForecastHandler):
        def log_message(self, format, *args):
            return

    sample_payload = {
        "model_type": "LSTM",
        "rmse": 1.25,
        "mae": 0.95,
        "dates": ["2024-01-01", "2024-01-02"],
        "actual_prices": [100.0, 101.0],
        "predicted_prices": [100.5, 101.2],
        "train_losses": [0.1, 0.05],
        "val_losses": [0.12, 0.06],
        "signal": generate_trading_signal(100.0, 101.2),
    }

    monkeypatch.setattr(web_app.training_manager, "cached_payload", sample_payload)
    monkeypatch.setattr(
        web_app.training_manager,
        "start_background_training",
        lambda cell_type="LSTM", epochs=35: (True, f"Started {cell_type} for {epochs} epochs"),
    )

    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), QuietHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()


def _request(port: int, method: str, path: str, body: str | None = None, headers: dict | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, raw
    finally:
        conn.close()


def test_http_endpoints_and_security_boundaries(test_server):
    status, html = _request(test_server, "GET", "/")
    assert status == 200
    assert "Stock" in html

    for sensitive_path in ("/app.py", "/data/sample_stock_data.csv", "/.git/config", "/unknown"):
        code, _ = _request(test_server, "GET", sensitive_path)
        assert code == 404

    code, status_raw = _request(test_server, "GET", "/api/status")
    assert code == 200
    assert "is_training" in json.loads(status_raw)

    code, forecast_raw = _request(test_server, "GET", "/api/forecast?cell_type=LSTM")
    assert code == 200
    assert json.loads(forecast_raw)["model_type"] == "LSTM"

    code, bad_forecast = _request(test_server, "GET", "/api/forecast?cell_type=TRANSFORMER")
    assert code == 400
    assert "error" in json.loads(bad_forecast)

    code, train_ok = _request(
        test_server,
        "POST",
        "/api/train",
        body=json.dumps({"cell_type": "gru", "epochs": 10}),
        headers={"Content-Type": "application/json"},
    )
    assert code == 200
    assert json.loads(train_ok)["success"] is True

    for invalid_payload in (
        {"cell_type": "INVALID", "epochs": 10},
        {"cell_type": "LSTM", "epochs": 0},
        {"cell_type": "LSTM", "epochs": 999},
        {"cell_type": "LSTM", "epochs": True},
        {"cell_type": "LSTM", "epochs": 12.5},
    ):
        code, _ = _request(
            test_server,
            "POST",
            "/api/train",
            body=json.dumps(invalid_payload),
            headers={"Content-Type": "application/json"},
        )
        assert code == 400

    code, _ = _request(
        test_server,
        "POST",
        "/api/train",
        body="{not-valid-json",
        headers={"Content-Type": "application/json"},
    )
    assert code == 400

    code, _ = _request(
        test_server,
        "POST",
        "/api/train",
        body="{}",
        headers={"Content-Length": str(web_app.MAX_REQUEST_BODY_BYTES + 1)},
    )
    assert code == 413


def test_regression_summary_and_split_guards(tmp_path):
    summary = calculate_regression_summary(
        np.array([100.0, 200.0, 300.0]),
        np.array([105.0, 195.0, 305.0]),
    )
    assert summary["mape_pct"] > 0.0
    assert summary["r2_score"] > 0.99
    assert summary["mean_bias"] == pytest.approx(5.0 / 3.0, rel=1e-3)

    bad_df = pd.DataFrame({"Date": ["2024-01-01"], "Close": [100.0]})
    with pytest.raises(ValueError, match="train_ratio"):
        split_data(bad_df, train_ratio=1.5)
    with pytest.raises(ValueError, match="at least 2 rows"):
        split_data(bad_df, train_ratio=0.8)

    bt = backtest_trading_strategy(np.array([100.0, 102.0, 101.0, 105.0]), np.array([100.0, 101.0, 100.0, 104.0]))
    assert "calmar_ratio" in bt
    assert "profit_factor" in bt


def test_health_endpoint_and_cli_parser(test_server):
    code, raw = _request(test_server, "GET", "/api/health")
    assert code == 200
    health = json.loads(raw)
    assert health["ok"] is True
    assert health["engine"] in ("PyTorch", "NumPy")
    assert health["model_cached"] is True

    parsed = run_pipeline.parse_cli_args(["--epochs", "15", "--window", "30", "--cell-type", "GRU", "--full"])
    assert parsed.epochs == 15
    assert parsed.window == 30
    assert parsed.cell_type == "GRU"
    assert parsed.full is True


def test_walk_forward_summary_and_signal_guards():
    actual = np.array([100.0, 102.0, 104.0, 106.0, 108.0, 110.0])
    predicted = np.array([101.0, 101.5, 104.5, 105.0, 109.0, 109.5])
    windows = walk_forward_rmse_summary(actual, predicted, horizon_splits=3)
    assert len(windows) == 3
    assert sum(w["samples"] for w in windows) == 6
    assert all(w["rmse"] >= 0.0 and w["mae"] >= 0.0 for w in windows)

    assert walk_forward_rmse_summary(np.array([]), np.array([])) == []
    with pytest.raises(ValueError, match="horizon_splits"):
        walk_forward_rmse_summary(actual, predicted, horizon_splits=0)

    safe_hold = generate_trading_signal(0.0, 105.0)
    assert safe_hold["action"] == "HOLD"
    assert safe_hold["delta_pct"] == 0.0

    with pytest.raises(ValueError, match="threshold_pct"):
        generate_trading_signal(100.0, 102.0, threshold_pct=-0.5)
