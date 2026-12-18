"""Invented designs, dates and values for retrieval tests. Tags are private scoring labels."""
from tests.test_behaviour import SyntheticCatalog, side_note

# id, issuer, face, currency, years, visible design, scoring tags
ROWS = [
    ("z1", "Zero euro souvenir notes", 0, "Euro", "2018", "Brandenburg Gate Berlin Germany", "zero germany berlin gate"),
    ("z2", "Zero euro souvenir notes", 0, "Euro", "2019", "Berlin Germany TV Tower", "zero germany berlin"),
    ("z3", "Zero euro souvenir notes", 0, "Euro", "2020", "Cologne Germany Cathedral", "zero germany"),
    ("z4", "Zero euro souvenir notes", 0, "Euro", "2016", "Eiffel Tower France", "zero"),
    ("z5", "Zero euro souvenir notes", 0, "Euro", "2017", "Italy Colosseum", "zero"),
    ("z6", "Zero euro souvenir notes", 0, "Euro", "2021", "Spain Sagrada Familia", "zero"),
    ("j1", "Japan", 1000, "Yen", "2004-2023", "Mount Fuji lake", "yen fuji"),
    ("j2", "Japan", 1000, "Yen", "2024", "Great wave", "yen"),
    ("j3", "Japan", 1000, "Yen", "1984-2003", "Cranes birds", "yen animal bird"),
    ("j4", "Japan", 5000, "Yen", "2024", "Flowers", ""),
    ("j5", "Japan", 10000, "Yen", "2024", "Station", ""),
    ("s1", "Switzerland", 20, "Francs", "2017", "Light", "swiss"),
    ("s2", "Switzerland", 50, "Francs", "2016", "Wind", "swiss"),
    ("s3", "Switzerland", 100, "Francs", "2019", "Water", "swiss"),
    ("s4", "Switzerland", 500, "Francs", "1920", "Mountain", ""),
    ("t1", "Germany", 10, "Mark", "1950", "Train steam locomotive", "rail steam"),
    ("t2", "Canada", 10, "Dollars", "2013", "Train diesel locomotive", "rail polymer"),
    ("t3", "India", 20, "Rupees", "2008", "Steam locomotive train", "rail steam"),
    ("t4", "Austria", 20, "Schilling", "1960", "Electric train", "rail"),
    ("w1", "New Zealand", 5, "Dollars", "2015", "Penguin bird", "penguin bird animal polymer"),
    ("w2", "India", 10, "Rupees", "2001", "Elephant tiger", "animal"),
    ("w3", "Australia", 20, "Dollars", "2019", "Kangaroo", "animal polymer"),
    ("w4", "Canada", 5, "Dollars", "2013", "Robot arm astronaut", "polymer"),
    ("w5", "Canada", 10, "Dollars", "2017", "Eagle bird and bear", "animal bird"),
    ("m1", "Serbia", 100, "Dinara", "2006", "Scientist Nikola Tesla", "science"),
    ("m2", "Poland", 20, "Zloty", "2011", "Scientist Marie Curie", "science"),
    ("m3", "Yugoslavia", 100, "Dinara", "1993", "Nikola Tesla scientist", "science"),
    ("p1", "Kenya", 50, "Shillings", "2010", "Map of Kenya", "map"),
    ("p2", "Brazil", 5, "Reais", "2005", "Map of Brazil", "map"),
    ("p3", "Egypt", 100, "Pounds", "2009", "World map", ""),
    ("u1", "Ukraine", 100, "Karbovantsiv", "1992", "Monument", ""),
    ("u2", "Ukraine", 100, "Hryvnia", "2014", "Poet", ""),
    ("v1", "France", 20, "Francs", "1975", "Round circular banknote", "shape"),
    ("v2", "Germany", 100, "Mark", "1920", "Triangular banknote", "shape"),
    ("d1", "China", 100, "Yuan", "2000", "Dragon", "dragon"),
    ("d2", "Bhutan", 10, "Ngultrum", "2006", "Dragon", "dragon"),
    ("d3", "Hong Kong", 100, "Dollars", "2010", "HSBC lion", "animal"),
    ("b1", "Zanzibar", 5, "Rupees", "1920", "Boats", ""),
    ("b2", "Tanzania", 100, "Shillings", "1995", "Tree", ""),
    ("b3", "East Germany", 100, "Mark", "1975", "Portrait", ""),
    ("b4", "Ottoman Empire", 1, "Lira", "1916", "Inscription", ""),
    ("b5", "Rhodesia", 2, "Dollars", "1974", "Tree", ""),
    ("b6", "Free City of Danzig", 10, "Gulden", "1924", "Harbour", ""),
    ("c1", "Transnistria", 10, "Rubles", "2010", "Portrait", ""),
    ("c2", "Somaliland", 500, "Shillings", "2012", "Market", ""),
    ("c3", "Faroe Islands", 100, "Kronur", "2011", "Coast", ""),
    ("g1", "Hungary", 1000, "Forint", "2000", "Magyar Nemzeti Bank", ""),
    ("g2", "Austria", 1000, "Kronen", "1920", "Palace", ""),
    ("g3", "Georgia", 10, "Lari", "2012", "Red portrait of man", ""),
    ("g4", "Guinea", 500, "Francs", "2015", "Portrait", ""),
    ("g5", "Mexico", 500, "Pesos", "2010", "Portrait", ""),
    ("g6", "Argentina", 500, "Pesos", "2016", "Jaguar", "animal"),
]
TAGS = {row[0]: set(row[-1].split()) for row in ROWS}
ISSUER = {row[0]: row[1] for row in ROWS}
DESIGN = {row[0]: row[5] for row in ROWS}
CURRENCY = {row[0]: row[3] for row in ROWS}
RECORD = {row[0]: f"{row[1]} {row[-1]}" for row in ROWS}  # issuer and tags: what "relevant" patterns match


class ObservedCatalog(SyntheticCatalog):
    """Keep the page available to the ranker, including items subsequently discarded."""

    def __init__(self, items):
        super().__init__(items)
        self.pages = []

    def _record(self, items):
        self.pages.append([item.id for item in items])
        return items

    def browse(self, *args, **kwargs):
        return self._record(super().browse(*args, **kwargs))

    def search(self, *args, **kwargs):
        return self._record(super().search(*args, **kwargs))

    def find_by_number(self, *args, **kwargs):
        return self._record(super().find_by_number(*args, **kwargs))


def catalog():
    items = []
    for key, country, value, unit, years, design, tags in ROWS:
        item = side_note(key, country, str(value), unit, years, reverse=design,
                         title=f"{value} {unit} - {design}")
        if "polymer" in tags.split():
            item.material = "polymer"
        items.append(item)
    return ObservedCatalog(items)
