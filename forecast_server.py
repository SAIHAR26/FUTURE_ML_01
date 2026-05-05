from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
HTML_PATH = BASE_DIR / "sales_ui.html"
CSV_PATH = BASE_DIR / "train.csv"
HOST = "127.0.0.1"
PORT = 8000


def train_model() -> dict:
    data = pd.read_csv(CSV_PATH)
    data["Order Date"] = pd.to_datetime(data["Order Date"], dayfirst=True)
    data = data.sort_values("Order Date")
    data["Month"] = data["Order Date"].dt.month
    data["Year"] = data["Order Date"].dt.year

    x = data[["Month", "Year"]]
    y = data["Sales"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, shuffle=False
    )

    model = LinearRegression()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    return {
        "model": model,
        "metrics": {
            "mae": float(mean_absolute_error(y_test, predictions)),
            "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
            "r2": float(r2_score(y_test, predictions)),
        },
    }


def build_forecast_response(month: int, year: int) -> dict:
    trained = train_model()
    model: LinearRegression = trained["model"]

    def forecast_for(target_month: int, target_year: int) -> float:
        frame = pd.DataFrame({"Month": [target_month], "Year": [target_year]})
        return float(model.predict(frame)[0])

    month_names = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]

    yearly_forecast = [
        {"month": index, "name": month_name, "value": forecast_for(index, year)}
        for index, month_name in enumerate(month_names, start=1)
    ]

    selected_prediction = forecast_for(month, year)
    average_forecast = sum(item["value"] for item in yearly_forecast) / len(yearly_forecast)
    peak_forecast = max(yearly_forecast, key=lambda item: item["value"])

    return {
        "selectedMonth": month,
        "selectedYear": year,
        "selectedPrediction": selected_prediction,
        "yearlyAverage": average_forecast,
        "peakForecast": peak_forecast,
        "yearlyForecast": yearly_forecast,
        "metrics": trained["metrics"],
        "coefficients": {
            "monthCoef": float(model.coef_[0]),
            "yearCoef": float(model.coef_[1]),
            "intercept": float(model.intercept_),
        },
    }


class ForecastHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path in ("/", "/index.html"):
            self.serve_html()
            return

        if parsed.path == "/api/forecast":
            self.serve_forecast(parsed.query)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def serve_html(self) -> None:
        html = HTML_PATH.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def serve_forecast(self, query: str) -> None:
        params = parse_qs(query)

        try:
            month = int(params.get("month", ["1"])[0])
            year = int(params.get("year", ["2019"])[0])
        except ValueError:
            self.send_error(HTTPStatus.BAD_REQUEST, "Month and year must be numbers")
            return

        if not 1 <= month <= 12:
            self.send_error(HTTPStatus.BAD_REQUEST, "Month must be between 1 and 12")
            return

        payload = build_forecast_response(month, year)
        body = json.dumps(payload).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), ForecastHandler)
    print(f"Sales forecasting app running at http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
