"""The fixed set of symbols the research experiments use.

These are constants, not user input. The stock list is large US companies as
they were known when this file was written, which means it only contains
companies that survived and stayed large: see the survivorship note in
research/README.md.
"""

STOCKS = sorted(set("""
AAPL MSFT NVDA GOOGL AMZN META ORCL CSCO INTC IBM QCOM TXN ADBE CRM AVGO AMD MU AMAT ADP INTU ACN NFLX EBAY HPQ
JPM BAC WFC C GS MS AXP BLK USB PNC SCHW BK COF MET PRU AIG ALL TRV CB MMC SPGI CME ICE V MA BRK-B
UNH JNJ PFE MRK ABT LLY BMY AMGN GILD MDT TMO DHR CVS CI HUM SYK BDX ISRG REGN VRTX BIIB ZTS ABBV
WMT PG KO PEP COST HD LOW MCD SBUX NKE TGT DIS CMCSA MDLZ CL KMB GIS MO PM EL TJX BKNG YUM F GM TSLA
CAT BA HON UNP UPS FDX LMT RTX GE MMM DE EMR ITW GD NOC CSX NSC WM ETN
XOM CVX COP SLB EOG OXY PSX VLO MPC KMI HAL
NEE DUK SO D AEP EXC LIN APD SHW ECL FCX NEM AMT PLD SPG CCI T VZ TMUS
""".split()))  # noqa: SIM905

# Market context series: broad market, volatility index, long Treasuries.
CONTEXT = ["SPY", "^VIX", "TLT"]

START = "2005-01-01"
END = "2026-10-31"

# Everything up to here may be used freely for fitting and model selection.
# Nothing after it is looked at until the final, single holdout run.
EXPLORATION_END = "2023-12-31"
VALIDATION_YEARS = [2019, 2020, 2021, 2022, 2023]
HOLDOUT_YEARS = [2024, 2025, 2026]
