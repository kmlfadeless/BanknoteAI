"""Countries and regions, found in the customer's words by local logic (no LLM, no catalog request).

Covers existing countries, countries that no longer exist (Soviet Union, Yugoslavia, ...), states that are not or only
partly recognised but issue money that is really used (Transnistria, Somaliland, ...) and fantasy / souvenir issuers
(not legal tender). Every entry has keyword variants: names, short names, adjectives, abbreviations and the names
written on the money ("USSR", "soviet", "CCCP", "СССР" all mean the Soviet Union).

Related countries: people often name a predecessor or successor ("a Russian note" may be Soviet or from the Russian
Empire). An existing country lists its predecessors, an old one its successors; they are searched too, but only
when their years fit the customer's years.

`find_places(text)` is the tool. Only when it finds nothing is the LLM's reading of the place used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

Status = Literal["current", "historical", "unrecognized", "fantasy"]


@dataclass(frozen=True)
class Country:
    code: str
    name: str
    status: Status
    regions: tuple[str, ...]
    year_from: int | None
    year_to: int | None  # None: still exists
    aliases: tuple[str, ...]
    related: tuple[str, ...]  # predecessors (existing country) or successors (old country, only with years)
    # When it existed, if not in one piece: the Baltic states 1918-1940 and again from 1990/91.
    periods: tuple[tuple[int | None, int | None], ...] = ()

    def active_in(self, year_from: int | None, year_to: int | None) -> bool:
        """Did the country exist in (part of) the customer's period? No period: yes."""
        if year_from is None and year_to is None:
            return True
        low, high = year_from or year_to, year_to or year_from
        return any((start is None or high >= start) and (end is None or low <= end)
                   for start, end in self.periods or ((self.year_from, self.year_to),))


@dataclass
class PlaceMatch:
    """What the customer's words say about where the item comes from."""

    countries: list[str] = field(default_factory=list)  # named by the customer (codes), in the order mentioned
    regions: list[str] = field(default_factory=list)  # "from Europe", "Balkan": region keys
    related: list[str] = field(default_factory=list)  # predecessors / successors of the named countries

    def __bool__(self) -> bool:
        return bool(self.countries or self.regions)


# --- Regions ----------------------------------------------------------------------------------------------------
REGIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    # key: (name, keyword variants)
    "europe": ("Europe", ("europe", "european")),
    "eastern_europe": ("Eastern Europe", ("eastern europe", "east europe", "eastern european", "eastern bloc",
                                          "east bloc", "soviet bloc", "warsaw pact")),
    "western_europe": ("Western Europe", ("western europe", "west europe", "western european")),
    "northern_europe": ("Northern Europe", ("northern europe", "scandinavia", "scandinavian", "nordic")),
    "southern_europe": ("Southern Europe", ("southern europe", "mediterranean")),
    "balkans": ("Balkans", ("balkans", "balkan", "former yugoslavia", "ex yugoslavia")),
    "baltics": ("Baltic states", ("baltics", "baltic", "baltic states", "baltic countries")),
    "asia": ("Asia", ("asia", "asian")),
    "east_asia": ("East Asia", ("east asia", "far east", "east asian")),
    "southeast_asia": ("Southeast Asia", ("southeast asia", "south east asia", "southeast asian", "indochina")),
    "south_asia": ("South Asia", ("south asia", "indian subcontinent", "south asian")),
    "central_asia": ("Central Asia", ("central asia", "central asian")),
    "middle_east": ("Middle East", ("middle east", "middle eastern", "near east", "arab world", "gulf states",
                                    "persian gulf")),
    "africa": ("Africa", ("africa", "african")),
    "north_africa": ("North Africa", ("north africa", "northern africa", "maghreb", "north african")),
    "sub_saharan_africa": ("Sub-Saharan Africa", ("sub saharan", "subsaharan", "west africa", "east africa",
                                                  "central africa", "southern africa")),
    "north_america": ("North America", ("north america", "north american")),
    "central_america": ("Central America", ("central america", "central american")),
    "caribbean": ("Caribbean", ("caribbean", "west indies", "antilles")),
    "south_america": ("South America", ("south america", "south american", "latin america", "latin american")),
    "oceania": ("Oceania", ("oceania", "pacific", "pacific islands", "australasia", "south pacific")),
}

# --- Countries --------------------------------------------------------------------------------------------------
# code | name | status | regions | years (several periods: space separated) | keyword variants (;) | related codes
# Names written on the money in other scripts are kept as keywords: customers read them off the item.
_DATA = """
af | Afghanistan | current | asia south_asia central_asia | 1709- | afghanistan; afghan |
al | Albania | current | europe southern_europe balkans | 1912- | albania; albanian; shqiperia; shqipëri |
dz | Algeria | current | africa north_africa | 1962- | algeria; algerian; algérie | french_algeria
ad | Andorra | current | europe southern_europe | 1278- | andorra; andorran |
ao | Angola | current | africa sub_saharan_africa | 1975- | angola; angolan | portuguese_angola
ag | Antigua and Barbuda | current | north_america caribbean | 1981- | antigua and barbuda; antigua; barbuda | east_caribbean
ar | Argentina | current | south_america | 1816- | argentina; argentine; argentinian; república argentina |
am | Armenia | current | asia europe | 1991- | armenia; armenian; hayastan | soviet_union armenian_ssr
au | Australia | current | oceania | 1901- | australia; australian; aussie |
at | Austria | current | europe western_europe | 1918- | austria; austrian; österreich; osterreich; republik österreich | austria_hungary austrian_empire
az | Azerbaijan | current | asia europe | 1991- | azerbaijan; azerbaijani; azeri; azərbaycan | soviet_union
bs | Bahamas | current | north_america caribbean | 1973- | bahamas; bahamian; the bahamas |
bh | Bahrain | current | asia middle_east | 1971- | bahrain; bahraini |
bd | Bangladesh | current | asia south_asia | 1971- | bangladesh; bangladeshi | pk
bb | Barbados | current | north_america caribbean | 1966- | barbados; barbadian; bajan | east_caribbean
by | Belarus | current | europe eastern_europe | 1991- | belarus; belarusian; belarussian; byelorussia; belorussia; byelorussian; беларусь; беларусі | soviet_union russian_empire
be | Belgium | current | europe western_europe | 1830- | belgium; belgian; belgique; belgië; belgie |
bz | Belize | current | north_america central_america | 1981- | belize; belizean | british_honduras
bj | Benin | current | africa sub_saharan_africa | 1960- | benin; beninese; dahomey | west_african_states
bt | Bhutan | current | asia south_asia | 1907- | bhutan; bhutanese |
bo | Bolivia | current | south_america | 1825- | bolivia; bolivian |
ba | Bosnia and Herzegovina | current | europe balkans southern_europe | 1992- | bosnia and herzegovina; bosnia; bosnian; herzegovina; bih | yugoslavia
bw | Botswana | current | africa sub_saharan_africa | 1966- | botswana; motswana |
br | Brazil | current | south_america | 1822- | brazil; brazilian; brasil |
bn | Brunei | current | asia southeast_asia | 1984- | brunei; bruneian; brunei darussalam |
bg | Bulgaria | current | europe eastern_europe balkans | 1878- | bulgaria; bulgarian; българия; balgariya |
bf | Burkina Faso | current | africa sub_saharan_africa | 1960- | burkina faso; burkinabe; upper volta | west_african_states
bi | Burundi | current | africa sub_saharan_africa | 1962- | burundi; burundian | belgian_congo
kh | Cambodia | current | asia southeast_asia | 1953- | cambodia; cambodian; kampuchea; khmer | french_indochina
cm | Cameroon | current | africa sub_saharan_africa | 1960- | cameroon; cameroonian; cameroun | central_african_states
ca | Canada | current | north_america | 1867- | canada; canadian |
cv | Cape Verde | current | africa | 1975- | cape verde; cabo verde; cape verdean |
cf | Central African Republic | current | africa sub_saharan_africa | 1960- | central african republic; centrafrique | central_african_states
td | Chad | current | africa sub_saharan_africa | 1960- | chad; chadian; tchad | central_african_states
cl | Chile | current | south_america | 1818- | chile; chilean |
cn | China | current | asia east_asia | 1949- | china; chinese; prc; people's republic of china; peoples republic of china; 中国; 中國人民銀行; renminbi | republic_of_china_1912
co | Colombia | current | south_america | 1810- | colombia; colombian |
km | Comoros | current | africa | 1975- | comoros; comorian; comores |
cg | Congo (Republic) | current | africa sub_saharan_africa | 1960- | republic of the congo; congo brazzaville; congo-brazzaville | central_african_states
cd | Congo (Democratic Republic) | current | africa sub_saharan_africa | 1960- | democratic republic of the congo; dr congo; drc; congo kinshasa; congo; congolese | belgian_congo zaire
cr | Costa Rica | current | north_america central_america | 1821- | costa rica; costa rican |
ci | Côte d'Ivoire | current | africa sub_saharan_africa | 1960- | côte d'ivoire; cote d'ivoire; cote divoire; ivory coast; ivorian | west_african_states
hr | Croatia | current | europe balkans southern_europe | 1991- | croatia; croatian; hrvatska | yugoslavia independent_state_of_croatia
cu | Cuba | current | north_america caribbean | 1902- | cuba; cuban |
cy | Cyprus | current | europe asia southern_europe | 1960- | cyprus; cypriot; kıbrıs; κύπρος |
cz | Czech Republic | current | europe eastern_europe | 1993- | czech republic; czechia; czech; česká republika; ceska republika; česko | czechoslovakia bohemia_moravia
dk | Denmark | current | europe northern_europe | 965- | denmark; danish; danmark |
dj | Djibouti | current | africa | 1977- | djibouti; djiboutian; french somaliland; afars and issas |
dm | Dominica | current | north_america caribbean | 1978- | dominica | east_caribbean
do | Dominican Republic | current | north_america caribbean | 1844- | dominican republic; dominican; república dominicana |
ec | Ecuador | current | south_america | 1830- | ecuador; ecuadorian |
eg | Egypt | current | africa north_africa middle_east | 1922- | egypt; egyptian; misr; مصر |
sv | El Salvador | current | north_america central_america | 1821- | el salvador; salvadoran; salvadorean |
gq | Equatorial Guinea | current | africa sub_saharan_africa | 1968- | equatorial guinea; equatoguinean; guinea ecuatorial | central_african_states
er | Eritrea | current | africa | 1993- | eritrea; eritrean | et
ee | Estonia | current | europe northern_europe baltics | 1918-1940 1991- | estonia; estonian; eesti | soviet_union
sz | Eswatini | current | africa sub_saharan_africa | 1968- | eswatini; swaziland; swazi |
et | Ethiopia | current | africa | 1270- | ethiopia; ethiopian; abyssinia |
fj | Fiji | current | oceania | 1970- | fiji; fijian |
fi | Finland | current | europe northern_europe | 1917- | finland; finnish; suomi; suomen pankki | russian_empire
fr | France | current | europe western_europe | 843- | france; french; république française; banque de france |
ga | Gabon | current | africa sub_saharan_africa | 1960- | gabon; gabonese | central_african_states
gm | Gambia | current | africa sub_saharan_africa | 1965- | gambia; gambian; the gambia |
ge | Georgia | current | asia europe | 1991- | georgia; georgian; sakartvelo; საქართველო | soviet_union
de | Germany | current | europe western_europe | 1990- | germany; german; deutschland; bundesrepublik deutschland; federal republic of germany; germany, federal republic of; brd; frg; deutsche bundesbank | west_germany east_germany allied_occupation_germany third_reich weimar_republic german_empire
gh | Ghana | current | africa sub_saharan_africa | 1957- | ghana; ghanaian; gold coast |
gr | Greece | current | europe southern_europe balkans | 1822- | greece; greek; hellas; hellenic; ελλάδα; ελλας |
gd | Grenada | current | north_america caribbean | 1974- | grenada; grenadian | east_caribbean
gt | Guatemala | current | north_america central_america | 1821- | guatemala; guatemalan |
gn | Guinea | current | africa sub_saharan_africa | 1958- | guinea; guinean; guinée |
gw | Guinea-Bissau | current | africa sub_saharan_africa | 1973- | guinea-bissau; guinea bissau; bissau-guinean | west_african_states portuguese_guinea
gy | Guyana | current | south_america | 1966- | guyana; guyanese; british guiana |
ht | Haiti | current | north_america caribbean | 1804- | haiti; haitian |
hn | Honduras | current | north_america central_america | 1821- | honduras; honduran |
hu | Hungary | current | europe eastern_europe | 1000- | hungary; hungarian; magyar; magyarország; magyar nemzeti bank | austria_hungary
is | Iceland | current | europe northern_europe | 1944- | iceland; icelandic; ísland |
in | India | current | asia south_asia | 1947- | india; indian; bharat; भारत; reserve bank of india | british_india
id | Indonesia | current | asia southeast_asia | 1945- | indonesia; indonesian; bank indonesia | netherlands_indies
ir | Iran | current | asia middle_east | 1501- | iran; iranian; persia; persian; ایران |
iq | Iraq | current | asia middle_east | 1932- | iraq; iraqi; العراق |
ie | Ireland | current | europe western_europe | 1922- | ireland; irish; éire; eire; republic of ireland |
il | Israel | current | asia middle_east | 1948- | israel; israeli; ישראל; bank of israel | palestine_mandate
it | Italy | current | europe southern_europe | 1861- | italy; italian; italia; repubblica italiana; banca d'italia |
jm | Jamaica | current | north_america caribbean | 1962- | jamaica; jamaican |
jp | Japan | current | asia east_asia | 660- | japan; japanese; nippon; nihon; 日本; 日本銀行 |
jo | Jordan | current | asia middle_east | 1946- | jordan; jordanian; الأردن |
kz | Kazakhstan | current | asia central_asia | 1991- | kazakhstan; kazakh; kazakhstani; қазақстан; казахстан | soviet_union
ke | Kenya | current | africa sub_saharan_africa | 1963- | kenya; kenyan | east_african_currency_board
ki | Kiribati | current | oceania | 1979- | kiribati; i-kiribati |
kp | North Korea | current | asia east_asia | 1948- | north korea; north korean; dprk; democratic people's republic of korea | korea_empire
kr | South Korea | current | asia east_asia | 1948- | south korea; south korean; korea; korean; republic of korea; 한국은행; 대한민국 | korea_empire
kw | Kuwait | current | asia middle_east | 1961- | kuwait; kuwaiti; الكويت |
kg | Kyrgyzstan | current | asia central_asia | 1991- | kyrgyzstan; kyrgyz; kirghizia; kirgizia; кыргызстан | soviet_union
la | Laos | current | asia southeast_asia | 1953- | laos; lao; laotian | french_indochina
lv | Latvia | current | europe northern_europe baltics | 1918-1940 1991- | latvia; latvian; latvija; lettland | soviet_union
lb | Lebanon | current | asia middle_east | 1943- | lebanon; lebanese; liban; لبنان |
ls | Lesotho | current | africa sub_saharan_africa | 1966- | lesotho; basotho; basutoland |
lr | Liberia | current | africa sub_saharan_africa | 1847- | liberia; liberian |
ly | Libya | current | africa north_africa | 1951- | libya; libyan; ليبيا |
li | Liechtenstein | current | europe western_europe | 1719- | liechtenstein |
lt | Lithuania | current | europe northern_europe baltics | 1918-1940 1990- | lithuania; lithuanian; lietuva; lietuvos | soviet_union russian_empire
lu | Luxembourg | current | europe western_europe | 1815- | luxembourg; luxembourgish; luxemburg; lëtzebuerg |
mg | Madagascar | current | africa | 1960- | madagascar; malagasy; madagasikara |
mw | Malawi | current | africa sub_saharan_africa | 1964- | malawi; malawian; nyasaland | rhodesia_nyasaland
my | Malaysia | current | asia southeast_asia | 1963- | malaysia; malaysian; bank negara malaysia | malaya
mv | Maldives | current | asia south_asia | 1965- | maldives; maldivian |
ml | Mali | current | africa sub_saharan_africa | 1960- | mali; malian | west_african_states french_west_africa
mt | Malta | current | europe southern_europe | 1964- | malta; maltese |
mh | Marshall Islands | current | oceania | 1986- | marshall islands; marshallese |
mr | Mauritania | current | africa north_africa | 1960- | mauritania; mauritanian | french_west_africa
mu | Mauritius | current | africa | 1968- | mauritius; mauritian |
mx | Mexico | current | north_america central_america | 1821- | mexico; mexican; méxico; estados unidos mexicanos; banco de méxico |
fm | Micronesia | current | oceania | 1986- | micronesia; micronesian |
md | Moldova | current | europe eastern_europe | 1991- | moldova; moldovan; moldavia; moldavian; republica moldova | soviet_union
mc | Monaco | current | europe western_europe | 1297- | monaco; monegasque |
mn | Mongolia | current | asia east_asia central_asia | 1911- | mongolia; mongolian; монгол; mongol |
me | Montenegro | current | europe balkans southern_europe | 2006- | montenegro; montenegrin; crna gora | yugoslavia serbia_and_montenegro
ma | Morocco | current | africa north_africa | 1956- | morocco; moroccan; maroc; المغرب |
mz | Mozambique | current | africa sub_saharan_africa | 1975- | mozambique; mozambican; moçambique | portuguese_mozambique
mm | Myanmar | current | asia southeast_asia | 1948- | myanmar; burma; burmese | british_burma
na | Namibia | current | africa sub_saharan_africa | 1990- | namibia; namibian; south west africa | za
nr | Nauru | current | oceania | 1968- | nauru; nauruan |
np | Nepal | current | asia south_asia | 1768- | nepal; nepalese; nepali |
nl | Netherlands | current | europe western_europe | 1581- | netherlands; dutch; holland; nederland; de nederlandsche bank |
nz | New Zealand | current | oceania | 1907- | new zealand; aotearoa |
ni | Nicaragua | current | north_america central_america | 1821- | nicaragua; nicaraguan |
ne | Niger | current | africa sub_saharan_africa | 1960- | niger; nigerien | west_african_states french_west_africa
ng | Nigeria | current | africa sub_saharan_africa | 1960- | nigeria; nigerian | british_west_africa
mk | North Macedonia | current | europe balkans southern_europe | 1991- | north macedonia; macedonia; macedonian; makedonija; македонија | yugoslavia
no | Norway | current | europe northern_europe | 872- | norway; norwegian; norge; noreg; norges bank |
om | Oman | current | asia middle_east | 1650- | oman; omani; muscat |
pk | Pakistan | current | asia south_asia | 1947- | pakistan; pakistani; state bank of pakistan | british_india
pw | Palau | current | oceania | 1994- | palau; palauan |
ps | Palestine | current | asia middle_east | 1988- | palestine; palestinian; west bank; gaza | palestine_mandate
pa | Panama | current | north_america central_america | 1903- | panama; panamanian |
pg | Papua New Guinea | current | oceania | 1975- | papua new guinea; png; papuan |
py | Paraguay | current | south_america | 1811- | paraguay; paraguayan |
pe | Peru | current | south_america | 1821- | peru; peruvian; perú |
ph | Philippines | current | asia southeast_asia | 1946- | philippines; philippine; filipino; pilipinas; bangko sentral |
pl | Poland | current | europe eastern_europe | 1918- | poland; polish; polska; rzeczpospolita polska; narodowy bank polski; prl | russian_empire
pt | Portugal | current | europe southern_europe | 1139- | portugal; portuguese; banco de portugal |
qa | Qatar | current | asia middle_east | 1971- | qatar; qatari |
ro | Romania | current | europe eastern_europe balkans | 1859- | romania; romanian; rumania; românia; banca naţională a româniei |
ru | Russia | current | europe asia eastern_europe | 1991- | russia; russian; russian federation; rossiya; россия; российская федерация; банк россии; bank of russia | soviet_union russian_empire rsfsr
rw | Rwanda | current | africa sub_saharan_africa | 1962- | rwanda; rwandan | belgian_congo
kn | Saint Kitts and Nevis | current | north_america caribbean | 1983- | saint kitts and nevis; st kitts; st. kitts; nevis | east_caribbean
lc | Saint Lucia | current | north_america caribbean | 1979- | saint lucia; st lucia; st. lucia | east_caribbean
vc | Saint Vincent and the Grenadines | current | north_america caribbean | 1979- | saint vincent; st vincent; st. vincent; grenadines | east_caribbean
ws | Samoa | current | oceania | 1962- | samoa; samoan; western samoa |
sm | San Marino | current | europe southern_europe | 301- | san marino; sammarinese |
st | São Tomé and Príncipe | current | africa | 1975- | são tomé and príncipe; sao tome and principe; sao tome |
sa | Saudi Arabia | current | asia middle_east | 1932- | saudi arabia; saudi; ksa; السعودية |
sn | Senegal | current | africa sub_saharan_africa | 1960- | senegal; senegalese; sénégal | west_african_states french_west_africa
rs | Serbia | current | europe balkans southern_europe | 2006- | serbia; serbian; srbija; србија | yugoslavia serbia_and_montenegro kingdom_of_serbia
sc | Seychelles | current | africa | 1976- | seychelles; seychellois |
sl | Sierra Leone | current | africa sub_saharan_africa | 1961- | sierra leone; sierra leonean | british_west_africa
sg | Singapore | current | asia southeast_asia | 1965- | singapore; singaporean | malaya
sk | Slovakia | current | europe eastern_europe | 1993- | slovakia; slovak; slovensko; slovenská republika | czechoslovakia slovak_state
si | Slovenia | current | europe balkans southern_europe | 1991- | slovenia; slovenian; slovene; slovenija | yugoslavia
sb | Solomon Islands | current | oceania | 1978- | solomon islands; solomon islander |
so | Somalia | current | africa | 1960- | somalia; somali; soomaaliya |
za | South Africa | current | africa sub_saharan_africa | 1910- | south africa; south african; rsa; suid-afrika; suid afrika; south african reserve bank |
ss | South Sudan | current | africa sub_saharan_africa | 2011- | south sudan; south sudanese | sd
es | Spain | current | europe southern_europe | 1479- | spain; spanish; españa; espana; banco de españa |
lk | Sri Lanka | current | asia south_asia | 1948- | sri lanka; sri lankan; ceylon; ceylonese |
sd | Sudan | current | africa north_africa | 1956- | sudan; sudanese; السودان |
sr | Suriname | current | south_america | 1975- | suriname; surinamese; surinam; dutch guiana |
se | Sweden | current | europe northern_europe | 1523- | sweden; swedish; sverige; sveriges riksbank; riksbank |
ch | Switzerland | current | europe western_europe | 1291- | switzerland; swiss; schweiz; suisse; svizzera; helvetia; helvetica; schweizerische nationalbank |
sy | Syria | current | asia middle_east | 1946- | syria; syrian; سوريا; سورية |
tw | Taiwan | unrecognized | asia east_asia | 1949- | taiwan; taiwanese; republic of china; formosa; 臺灣; 台灣; 中華民國 | republic_of_china_1912
tj | Tajikistan | current | asia central_asia | 1991- | tajikistan; tajik; tadzhikistan; тоҷикистон | soviet_union
tz | Tanzania | current | africa sub_saharan_africa | 1964- | tanzania; tanzanian; tanganyika; zanzibar | east_african_currency_board
th | Thailand | current | asia southeast_asia | 1238- | thailand; thai; siam; siamese; ประเทศไทย |
tl | Timor-Leste | current | asia southeast_asia | 2002- | timor-leste; timor leste; east timor; timorese |
tg | Togo | current | africa sub_saharan_africa | 1960- | togo; togolese | west_african_states
to | Tonga | current | oceania | 1875- | tonga; tongan |
tt | Trinidad and Tobago | current | north_america caribbean | 1962- | trinidad and tobago; trinidad; tobago; trinidadian |
tn | Tunisia | current | africa north_africa | 1956- | tunisia; tunisian; tunisie |
tr | Turkey | current | europe asia middle_east | 1923- | turkey; turkish; türkiye; turkiye; türkiye cumhuriyet merkez bankası | ottoman_empire
tm | Turkmenistan | current | asia central_asia | 1991- | turkmenistan; turkmen; türkmenistan | soviet_union
tv | Tuvalu | current | oceania | 1978- | tuvalu; tuvaluan |
ug | Uganda | current | africa sub_saharan_africa | 1962- | uganda; ugandan | east_african_currency_board
ua | Ukraine | current | europe eastern_europe | 1991- | ukraine; ukrainian; україна; ukraina; national bank of ukraine; національний банк україни | soviet_union ukrainian_peoples_republic russian_empire
ae | United Arab Emirates | current | asia middle_east | 1971- | united arab emirates; uae; emirati; emirates; dubai; abu dhabi |
gb | United Kingdom | current | europe western_europe northern_europe | 1707- | united kingdom; uk; great britain; britain; british; england; scotland; scottish; wales; welsh; northern ireland; bank of england |
us | United States | current | north_america | 1776- | united states; united states of america; usa; us; america; american; federal reserve | confederate_states
uy | Uruguay | current | south_america | 1828- | uruguay; uruguayan |
uz | Uzbekistan | current | asia central_asia | 1991- | uzbekistan; uzbek; oʻzbekiston; o'zbekiston; узбекистан | soviet_union
vu | Vanuatu | current | oceania | 1980- | vanuatu; ni-vanuatu; new hebrides |
va | Vatican City | current | europe southern_europe | 1929- | vatican; vatican city; holy see; città del vaticano; papal | papal_states
ve | Venezuela | current | south_america | 1811- | venezuela; venezuelan; banco central de venezuela |
vn | Vietnam | current | asia southeast_asia | 1945- | vietnam; viet nam; vietnamese; việt nam | south_vietnam french_indochina
ye | Yemen | current | asia middle_east | 1990- | yemen; yemeni; اليمن | south_yemen north_yemen
zm | Zambia | current | africa sub_saharan_africa | 1964- | zambia; zambian; northern rhodesia | rhodesia_nyasaland
zw | Zimbabwe | current | africa sub_saharan_africa | 1980- | zimbabwe; zimbabwean | rhodesia rhodesia_nyasaland
xk | Kosovo | unrecognized | europe balkans | 2008- | kosovo; kosovar; kosova | yugoslavia rs
eu | Eurozone | current | europe | 1999- | eurozone; euro area; european union; eu; euro banknote; euro note; european central bank; ecb |
east_caribbean | Eastern Caribbean States | current | north_america caribbean | 1965- | eastern caribbean; east caribbean; ec dollar; eastern caribbean central bank; ecc |
west_african_states | West African States (BCEAO) | current | africa sub_saharan_africa | 1959- | west african states; bceao; cfa franc; west african cfa | french_west_africa
central_african_states | Central African States (BEAC) | current | africa sub_saharan_africa | 1972- | central african states; beac; central african cfa | french_equatorial_africa
hk | Hong Kong | current | asia east_asia | 1842- | hong kong; hongkong; 香港 |
mo | Macau | current | asia east_asia | 1557- | macau; macao; 澳門 |
gi | Gibraltar | current | europe southern_europe | 1713- | gibraltar |
fk | Falkland Islands | current | south_america | 1833- | falkland islands; falklands; malvinas |
je | Jersey | current | europe western_europe | 1204- | jersey |
gg | Guernsey | current | europe western_europe | 1204- | guernsey |
im | Isle of Man | current | europe western_europe | 1866- | isle of man; manx |
bm | Bermuda | current | north_america caribbean | 1609- | bermuda; bermudian |
ky | Cayman Islands | current | north_america caribbean | 1962- | cayman islands; caymanian; cayman |
aw | Aruba | current | south_america caribbean | 1986- | aruba; aruban | netherlands_antilles
cw | Curaçao and Sint Maarten | current | south_america caribbean | 2010- | curaçao; curacao; sint maarten | netherlands_antilles
pf | French Pacific Territories | current | oceania | 1945- | french polynesia; new caledonia; tahiti; cfp franc; french pacific |
sh | Saint Helena | current | africa | 1659- | saint helena; st helena; ascension |
fo | Faroe Islands | current | europe northern_europe | 1948- | faroe islands; faroese; føroyar |
gl | Greenland | current | north_america northern_europe | 1979- | greenland; greenlandic; kalaallit nunaat |
soviet_union | Soviet Union | historical | europe asia eastern_europe | 1922-1991 | soviet union; soviet; soviets; ussr; u.s.s.r.; cccp; c.c.c.p.; ссср; союз советских социалистических республик; union of soviet socialist republics; государственный банк ссср; gosbank | ru ua by kz uz ge am az md lt lv ee kg tj tm rsfsr
rsfsr | Russian SFSR | historical | europe asia eastern_europe | 1917-1923 | rsfsr; russian sfsr; рсфср; russian socialist federative soviet republic; soviet russia | soviet_union ru
russian_empire | Russian Empire | historical | europe asia eastern_europe | 1721-1917 | russian empire; imperial russia; tsarist russia; czarist russia; tsarist; czarist; российская империя; государственный кредитный билет | ru soviet_union fi pl ua by
russian_civil_war | Russian Civil War issues | historical | europe asia eastern_europe | 1917-1923 | russian civil war; white army; north russia; south russia; siberia; kerenski; kerensky; provisional government | ru soviet_union
ukrainian_peoples_republic | Ukrainian People's Republic | historical | europe eastern_europe | 1917-1921 | ukrainian people's republic; ukrainian peoples republic; unr; українська народна республіка | ua
armenian_ssr | Transcaucasian issues | historical | asia europe | 1918-1924 | transcaucasia; transcaucasian; zsfsr | am ge az
yugoslavia | Yugoslavia | historical | europe balkans southern_europe | 1918-2003 | yugoslavia; yugoslav; yugoslavian; jugoslavija; југославија; sfrj; sfry; kingdom of yugoslavia; narodna banka jugoslavije | rs hr si ba mk me xk serbia_and_montenegro
serbia_and_montenegro | Serbia and Montenegro | historical | europe balkans | 2003-2006 | serbia and montenegro; srbija i crna gora | rs me
kingdom_of_serbia | Kingdom of Serbia | historical | europe balkans | 1882-1918 | kingdom of serbia | yugoslavia rs
independent_state_of_croatia | Independent State of Croatia | historical | europe balkans | 1941-1945 | independent state of croatia; ndh; nezavisna država hrvatska | hr
czechoslovakia | Czechoslovakia | historical | europe eastern_europe | 1918-1992 | czechoslovakia; czechoslovak; czechoslovakian; československo; ceskoslovensko; čssr; cssr; republika československá | cz sk
bohemia_moravia | Bohemia and Moravia | historical | europe eastern_europe | 1939-1945 | bohemia and moravia; protectorate of bohemia; böhmen und mähren; cechy a morava | cz
slovak_state | Slovak State | historical | europe eastern_europe | 1939-1945 | slovak state; slovenský štát; slovensky stat | sk
east_germany | East Germany | historical | europe eastern_europe | 1949-1990 | east germany; east german; gdr; ddr; german democratic republic; deutsche demokratische republik; deutsche notenbank; staatsbank der ddr | de
west_germany | West Germany | historical | europe western_europe | 1949-1990 | west germany; west german; bank deutscher länder; bank deutscher lander | de
allied_occupation_germany | Allied occupation of Germany | historical | europe | 1945-1949 | allied occupation; allied military currency; alliierte militärbehörde | de
third_reich | Germany (Third Reich) | historical | europe | 1933-1945 | third reich; nazi germany | de
weimar_republic | Weimar Republic | historical | europe | 1918-1933 | weimar republic; weimar; notgeld; rentenmark; reichsbanknote | de
german_empire | German Empire | historical | europe | 1871-1918 | german empire; imperial germany; kaiserreich; deutsches reich; reichsbank; reichskassenschein | weimar_republic third_reich de
austria_hungary | Austria-Hungary | historical | europe | 1867-1918 | austria-hungary; austria hungary; austro-hungarian; austro hungarian; österreichisch-ungarische bank; k.u.k. | at hu cz sk hr si ua pl ro
austrian_empire | Austrian Empire | historical | europe | 1804-1867 | austrian empire; privilegirte oesterreichische national-bank | at austria_hungary
ottoman_empire | Ottoman Empire | historical | europe asia middle_east | 1299-1922 | ottoman empire; ottoman; osmanli; osmanlı; turkish empire | tr
papal_states | Papal States | historical | europe southern_europe | 754-1870 | papal states; stato pontificio | va
kingdom_of_italy | Kingdom of Italy | historical | europe southern_europe | 1861-1946 | kingdom of italy; regno d'italia | it
spanish_republic | Second Spanish Republic | historical | europe southern_europe | 1931-1939 | second spanish republic; spanish republic; spanish civil war | es
confederate_states | Confederate States of America | historical | north_america | 1861-1865 | confederate states; confederate; confederacy; csa | us
republic_of_china_1912 | Republic of China (mainland) | historical | asia east_asia | 1912-1949 | republic of china 1912; nationalist china; central bank of china; bank of communications; manchukuo | cn tw
korea_empire | Korea (before 1945) | historical | asia east_asia | 1897-1945 | korean empire; chosen; bank of chosen; joseon | kp kr
manchukuo | Manchukuo | historical | asia east_asia | 1932-1945 | manchukuo; manchuria; 滿洲國 | cn
south_vietnam | South Vietnam | historical | asia southeast_asia | 1955-1975 | south vietnam; south vietnamese; republic of vietnam; việt nam cộng hòa | vn
french_indochina | French Indochina | historical | asia southeast_asia | 1887-1954 | french indochina; indochine; indochine française; banque de l'indochine | vn la kh
british_india | British India | historical | asia south_asia | 1858-1947 | british india; india british; government of india | in pk bd mm
british_burma | Burma (British) | historical | asia southeast_asia | 1937-1948 | british burma | mm
malaya | Malaya and British Borneo | historical | asia southeast_asia | 1946-1967 | malaya; british borneo; malaya and british borneo; straits settlements | my sg bn
netherlands_indies | Netherlands Indies | historical | asia southeast_asia | 1800-1949 | netherlands indies; dutch east indies; nederlandsch-indië; javasche bank | id
palestine_mandate | Palestine (British Mandate) | historical | asia middle_east | 1920-1948 | palestine mandate; mandatory palestine; palestine currency board | il ps jo
south_yemen | South Yemen | historical | asia middle_east | 1967-1990 | south yemen; people's democratic republic of yemen; pdry; aden | ye
north_yemen | North Yemen | historical | asia middle_east | 1962-1990 | north yemen; yemen arab republic | ye
rhodesia | Rhodesia | historical | africa sub_saharan_africa | 1965-1979 | rhodesia; rhodesian; southern rhodesia | zw
rhodesia_nyasaland | Rhodesia and Nyasaland | historical | africa sub_saharan_africa | 1953-1963 | rhodesia and nyasaland; federation of rhodesia | zw zm mw
zaire | Zaire | historical | africa sub_saharan_africa | 1971-1997 | zaire; zairean; zaïre | cd
belgian_congo | Belgian Congo | historical | africa sub_saharan_africa | 1908-1960 | belgian congo; congo belge; ruanda-urundi; ruanda urundi | cd rw bi
french_west_africa | French West Africa | historical | africa sub_saharan_africa | 1895-1958 | french west africa; afrique occidentale française; aof | west_african_states sn ml ne mr
french_equatorial_africa | French Equatorial Africa | historical | africa sub_saharan_africa | 1910-1958 | french equatorial africa; afrique équatoriale française; aef | central_african_states
french_algeria | Algeria (French) | historical | africa north_africa | 1830-1962 | french algeria; banque de l'algérie | dz
british_west_africa | British West Africa | historical | africa sub_saharan_africa | 1912-1965 | british west africa; west african currency board | ng gh sl gm
east_african_currency_board | East Africa (Currency Board) | historical | africa sub_saharan_africa | 1919-1966 | east african currency board; british east africa | ke tz ug
portuguese_angola | Angola (Portuguese) | historical | africa sub_saharan_africa | 1575-1975 | portuguese angola; banco de angola | ao
portuguese_mozambique | Mozambique (Portuguese) | historical | africa sub_saharan_africa | 1498-1975 | portuguese mozambique; banco nacional ultramarino moçambique | mz
portuguese_guinea | Portuguese Guinea | historical | africa sub_saharan_africa | 1879-1974 | portuguese guinea | gw
british_honduras | British Honduras | historical | north_america central_america | 1862-1981 | british honduras | bz
netherlands_antilles | Netherlands Antilles | historical | south_america caribbean | 1954-2010 | netherlands antilles; nederlandse antillen | aw cw
biafra | Biafra | historical | africa sub_saharan_africa | 1967-1970 | biafra; biafran | ng
katanga | Katanga | historical | africa sub_saharan_africa | 1960-1963 | katanga | cd
transnistria | Transnistria | unrecognized | europe eastern_europe | 1990- | transnistria; transnistrian; pridnestrovie; pridnestrovian; pmr; приднестровье; приднестровская молдавская республика | md soviet_union
somaliland | Somaliland | unrecognized | africa | 1991- | somaliland; somalilander | so
abkhazia | Abkhazia | unrecognized | asia europe | 1999- | abkhazia; abkhaz; abkhazian; аҧсны; абхазия | ge
south_ossetia | South Ossetia | unrecognized | asia europe | 1991- | south ossetia; ossetia; ossetian | ge
northern_cyprus | Northern Cyprus | unrecognized | europe asia | 1983- | northern cyprus; turkish republic of northern cyprus; trnc; kktc | cy
artsakh | Nagorno-Karabakh (Artsakh) | unrecognized | asia | 1991-2023 | nagorno-karabakh; nagorno karabakh; karabakh; artsakh | az am
western_sahara | Sahrawi Republic (Western Sahara) | unrecognized | africa north_africa | 1976- | western sahara; sahrawi; sadr | ma
donetsk_luhansk | Donetsk / Luhansk (occupied) | unrecognized | europe eastern_europe | 2014-2022 | donetsk people's republic; luhansk people's republic; dnr; lnr; dpr; lpr | ua
sealand | Sealand | fantasy | europe | 1967- | sealand; principality of sealand |
antarctica | Antarctica (fantasy) | fantasy | | 1996- | antarctica; antarctic; antarctica overseas exchange office |
hutt_river | Hutt River | fantasy | oceania | 1970-2020 | hutt river; hutt river province |
zero_euro | Zero euro souvenir notes | fantasy | europe | 2015- | zero euro; 0 euro; 0 euro souvenir; euro souvenir; souvenir euro |
"""


@lru_cache(maxsize=1)
def countries() -> dict[str, Country]:
    result = {}
    for line in _DATA.strip().splitlines():
        code, name, status, regions, years, aliases, related = (part.strip() for part in line.split("|"))
        periods = tuple((int(low) if low else None, int(high) if high else None)
                        for low, _, high in (span.partition("-") for span in years.split()))
        result[code] = Country(
            code=code, name=name, status=status,  # type: ignore[arg-type]
            regions=tuple(regions.split()), periods=periods if len(periods) > 1 else (),
            year_from=periods[0][0] if periods else None, year_to=periods[-1][1] if periods else None,
            aliases=tuple(a.strip().lower() for a in aliases.split(";") if a.strip()), related=tuple(related.split()),
        )
    return result


def country(code: str) -> Country | None:
    return countries().get(code)


def name_of(code: str) -> str:
    entry = country(code)
    return entry.name if entry else REGIONS.get(code, (code,))[0]


@lru_cache(maxsize=1)
def _keywords() -> list[tuple[str, str, str]]:
    """(keyword, kind, code), longest first, so "russian empire" wins over "russian"."""
    pairs = [(_normalize(a).strip(), "country", c.code) for c in countries().values() for a in c.aliases]
    pairs += [(_normalize(a).strip(), "region", key) for key, (_, aliases) in REGIONS.items() for a in aliases]
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)


def _normalize(text: str) -> str:
    """Lower case, one space between words, dots kept only inside words ("u.s.s.r", not "ussr.")."""
    text = text.lower().replace("’", "'").replace("ё", "е")
    text = re.sub(r"[^\w'.\-]+", " ", text)
    text = re.sub(r"\.(?=\s|$)|(?<=\s)[-']|[-'](?=\s)", " ", " " + text + " ")
    return " " + " ".join(text.split()) + " "


# Keywords that are also common words or short abbreviations: they count only when written as a name ("Chad",
# "Turkey", "US"), not in "a turkey on it" or "us".
_AMBIGUOUS = {"us", "chad", "jordan", "georgia", "turkey", "china", "guinea", "jersey", "niger", "png", "csa", "ecc",
              "eu", "uk", "pmr", "dnr", "lnr", "dpr", "lpr", "rf", "ksa", "rsa", "unr", "sadr", "aof", "aef", "brd",
              "frg", "gdr", "ddr", "drc", "uae", "ecb", "bih", "dprk", "trnc", "kktc", "pdry", "ndh", "zsfsr"}


def find_places(text: str, year_from: int | None = None, year_to: int | None = None) -> PlaceMatch:
    """Countries and regions in the customer's words. "Soviet or Russian" gives both; related countries (predecessors
    and successors) are added when they existed in the customer's period."""
    normalized = _normalize(text)
    match = PlaceMatch()
    for keyword, kind, code in _keywords():
        needle = f" {keyword} "
        if needle not in normalized:
            continue
        if keyword in _AMBIGUOUS and not re.search(
                rf"(?<!\w)(?:{re.escape(keyword.capitalize())}|{re.escape(keyword.upper())})(?!\w)", text):
            continue
        normalized = normalized.replace(needle, " " * len(needle))  # consumed: "russian empire" is not also "russian"
        target = match.countries if kind == "country" else match.regions
        if code not in target:
            target.append(code)
    # Order by position in the text: the first mentioned country first.
    plain = _normalize(text)
    match.countries.sort(key=lambda c: min((plain.find(f" {k} ") for k, kind, code in _keywords()
                                            if code == c and kind == "country" and f" {k} " in plain), default=0))
    match.related = related_for(match.countries, year_from, year_to)
    # The named countries themselves are kept even if the years do not fit: the customer may be wrong about either.
    return match


def related_for(codes: list[str], year_from: int | None = None, year_to: int | None = None) -> list[str]:
    """Predecessors / successors of the named countries that existed in the period. An old country's successors
    only with a period: "a Soviet note" does not search its 15 successors."""
    related: list[str] = []
    for code in codes:
        entry = country(code)
        if entry is None or (entry.status == "historical" and year_from is None and year_to is None):
            continue
        for other in entry.related:
            candidate = country(other)
            if candidate and other not in codes and other not in related and candidate.active_in(year_from, year_to):
                related.append(other)
    return related


def in_regions(code: str, regions: list[str]) -> bool:
    entry = country(code)
    return bool(entry and set(entry.regions) & set(regions))


def countries_in_regions(regions: list[str], year_from: int | None = None, year_to: int | None = None) -> list[str]:
    return [c.code for c in countries().values()
            if set(c.regions) & set(regions) and c.status != "fantasy" and c.active_in(year_from, year_to)]


def _without_years(name: str) -> str:
    """"Russian Empire (1547-1917)" -> "Russian Empire"; "Ukraine (civil war)" stays as it is."""
    return re.sub(r"\([^)]*\d[^)]*\)", " ", name)


def years_in_name(name: str) -> tuple[int, int | None] | None:
    """"Germany (1871-1948)" -> (1871, 1948); "(1991-date)" -> (1991, None); no years -> None."""
    match = re.search(r"\((\d{3,4})\s*-\s*(\d{3,4}|date|today)?\)", name)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)) if (match.group(2) or "").isdigit() else None


@lru_cache(maxsize=1)
def _exact_names() -> dict[str, str]:
    """Normalized name or keyword -> country code, for exact matches of catalog issuer names."""
    names: dict[str, str] = {}
    for entry in countries().values():
        for name in (entry.name, *entry.aliases):
            names.setdefault(_normalize(_without_years(name)).strip(), entry.code)
    return names


def match_issuer(name: str) -> tuple[str | None, bool]:
    """A catalog's issuer name -> (country code, exact). Exact: the whole name (without years in brackets) is one
    of our names or keywords, e.g. "Soviet Union", "Russian Empire (1547-1917)". Otherwise the most specific country
    mentioned in it, e.g. "Georgia within the Russian Empire" -> not exact; "Chinese Soviet Republic" is no exact
    match for the Soviet Union, so it is only used when nothing matches exactly."""
    plain = _without_years(name)
    exact = _exact_names().get(_normalize(plain).strip())
    if exact:
        return exact, True
    found = find_places(plain.replace(">", " ").replace(",", " "))
    return (found.countries[-1] if found.countries else None), False


def is_main_name(code: str, name: str) -> bool:
    """Is the catalog's name our main name of the country (not one of its keywords)?"""
    entry = country(code)
    return bool(entry) and _normalize(_without_years(name)).strip() == _normalize(entry.name).strip()


def identify_issuer(name: str) -> str | None:
    """The country code for a catalog's issuer name, e.g. "Soviet Union" or "Russia > Russian Empire"."""
    return match_issuer(name)[0]
