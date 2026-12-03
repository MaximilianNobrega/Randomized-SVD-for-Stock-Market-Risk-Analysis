import numpy
import pandas
import yfinance
import requests
import io

START = "2015-01-01"
END = "2025-12-31"


TOP10 = ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN","META", "AVGO", "TSLA", "BRK-B", "JPM"]

def download_prices(tickers):

    data = yfinance.download(
        tickers,
        start=START,
        end=END,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    prices = data["Close"]

   
    failed = []
    for t in prices.columns:
        column = prices[t]
        if column.isna().all():
            failed.append(t)

    for t in failed:
        retry = yfinance.download(
            t,
            start=START,
            end=END,
            auto_adjust=True,
            progress=False,
        )
        if not retry.empty:
            close = retry["Close"]
            prices[t] = close.squeeze()

    return prices

def clean_and_returns(prices, max_missing=0.05):
    missing_fraction = prices.isna().mean()
    keep_columns = missing_fraction <= max_missing
    prices = prices.loc[:, keep_columns]
    prices = prices.dropna()
    log_prices = numpy.log(prices)
    returns = log_prices.diff()
    returns = returns.dropna()
    return prices, returns

raw10 = download_prices(TOP10)
p10, r10 = clean_and_returns(raw10)
p10.to_csv("prices_top10.csv")
r10.to_csv("returns_top10.csv")
print("Top 10 returns matrix:", r10.shape)

def get_sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)
    html = response.text #lets request look like a browser
    html_file = io.StringIO(html)
    all_tables = pandas.read_html(html_file)
    table = all_tables[0]
    symbols = table["Symbol"]
    symbols = symbols.str.replace(".", "-", regex=False) #wikipedia uses BRK.B, yahoo uses BRK-B
    ticker_list = symbols.tolist()
    return ticker_list

sp500_tickers = get_sp500_tickers()
raw500 = download_prices(sp500_tickers)
p500, r500 = clean_and_returns(raw500)

p500.to_csv("prices_sp500.csv")
r500.to_csv("returns_sp500.csv")
print("S&P 500 returns matrix:", r500.shape)

def standardize(returns):
    mean = returns.mean()
    std = returns.std()
    standardized = (returns - mean) / std
    return standardized


standardized10 = standardize(r10)
X = standardized10.values 

X_T = X.T
T = X.shape[0]
C = X_T @ X / T

diagonal = numpy.diag(C)
print("Correlation diag (should be ~1):", numpy.round(diagonal, 3)) 

corr_table = pandas.DataFrame(C, index=r10.columns, columns=r10.columns)
print(corr_table.round(2))
