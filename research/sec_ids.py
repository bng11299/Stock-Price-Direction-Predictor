"""SEC registration numbers (CIKs) for the research stocks.

These are constants, not user input. Each number was checked on 2026-11-14
against SEC's own record for it (company name and listed ticker).

A company that reorganises is given a new number and its older filings stay
under the old one. Where that happened the current number comes first and the
earlier ones follow, so that the older filings are found too.
"""

CIKS = {
    "AAPL": [320193], "ABBV": [1551152], "ABT": [1800], "ADBE": [796343], "ADP": [8670],
    "AEP": [4904], "AIG": [5272], "ALL": [899051], "AMAT": [6951], "AMD": [2488], "AMGN": [318154],
    "AMT": [1053507], "AMZN": [1018724], "APD": [2969], "AXP": [4962], "BA": [12927],
    "BAC": [70858], "BDX": [10795], "BIIB": [875045], "BKNG": [1075531], "BMY": [14272], "BRK-B": [1067983],
    "C": [831001], "CAT": [18230], "CB": [896159], "CCI": [1051470], "CL": [21665], "CMCSA": [1166691],
    "CME": [1156375], "COF": [927628], "COP": [1163165], "COST": [909832], "CRM": [1108524], "CSCO": [858877],
    "CSX": [277948], "CVS": [64803], "CVX": [93410], "D": [715957], "DE": [315189], "DHR": [313616],
    "DUK": [1326160], "EBAY": [1065088], "ECL": [31462], "EL": [1001250], "EMR": [32604],
    "EOG": [821189], "EXC": [1109357], "F": [37996], "FCX": [831259], "FDX": [1048911],
    "GD": [40533], "GE": [40545], "GILD": [882095], "GIS": [40704], "GM": [1467858], "GS": [886982],
    "HAL": [45012], "HD": [354950], "HON": [773840], "HPQ": [47217], "HUM": [49071], "IBM": [51143],
    "INTC": [50863], "INTU": [896878], "ISRG": [1035267], "ITW": [49826], "JNJ": [200406],
    "JPM": [19617], "KMB": [55785], "KMI": [1506307], "KO": [21344], "LLY": [59478],
    "LMT": [936468], "LOW": [60667], "MA": [1141391], "MCD": [63908], "MDLZ": [1103982],
    "MET": [1099219], "META": [1326801], "MMM": [66740], "MO": [764180], "MPC": [1510295], "MRK": [310158],
    "MS": [895421], "MSFT": [789019], "MU": [723125], "NEE": [753308], "NEM": [1164727], "NFLX": [1065280],
    "NKE": [320187], "NOC": [1133421], "NSC": [702165], "NVDA": [1045810], "ORCL": [1341439], "OXY": [797468],
    "PEP": [77476], "PFE": [78003], "PG": [80424], "PLD": [1045609], "PM": [1413329], "PNC": [713676],
    "PRU": [1137774], "PSX": [1534701], "QCOM": [804328], "REGN": [872589], "RTX": [101829], "SBUX": [829224],
    "SCHW": [316709], "SHW": [89800], "SLB": [87347], "SO": [92122], "SPG": [1063761], "SPGI": [64040],
    "SYK": [310764], "T": [732717], "TGT": [27419], "TJX": [109198], "TMO": [97745], "TMUS": [1283699],
    "TRV": [86312], "TSLA": [1318605], "TXN": [97476], "UNH": [731766], "UNP": [100885], "UPS": [1090727],
    "USB": [36104], "V": [1403161], "VLO": [1035002], "VRTX": [875320], "VZ": [732712], "WFC": [72971],
    "WM": [823768], "WMT": [104169], "YUM": [1041061], "ZTS": [1555280],
    # Listed under a newer ticker today (BNY and MRSH); Yahoo has no prices under the old one.
    "BK": [1390777], "MMC": [62709],
    # Companies that re-registered: current number first, earlier ones after.
    "ACN": [1467373, 1134538],            # 2009
    "AVGO": [1730168, 1649338, 1441634],  # 2018 and 2016
    "BLK": [2012383, 1364742],            # October 2024
    "CI": [1739940, 701221],              # 2018
    "DIS": [1744489, 1001039],            # 2019
    "ETN": [1551182, 31277],              # 2012
    "GOOGL": [1652044, 1288776],          # Alphabet took over from Google Inc. in October 2015
    "ICE": [1571949, 1174746],            # 2013
    "LIN": [1707925, 884905],             # 2018, formerly Praxair
    "MDT": [1613103, 64670],              # 2015
    "XOM": [2115436, 34088],              # July 2026
}
