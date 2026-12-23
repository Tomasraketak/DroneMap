<img src="dronemap/web/logo.svg" alt="Logo DroneMap" width="96">

# DroneMap

Z videa z dronu složí leteckou mapu a položí ji přes satelitní podklad. Dělaný pro DJI Mini 2 SE s kamerou sklopenou kolmo dolů. Všechno se počítá ve vašem počítači, videa se nikam neposílají.

![Mapa z dronu položená přes mapový podklad](docs/nahled.jpg)

*Ukázka je ze simulovaného letu nad Telčí. Video pro ni vzniklo z ortofota ČÚZK.*

## Instalace (Windows 10 a 11)

Otevřete **Příkazový řádek** (Start → napište `cmd` → Enter), vložte tento příkaz a potvrďte:

```bat
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/Tomasraketak/DroneMap/HEAD/windows/install.ps1 | iex"
```

Na ploše vznikne ikona **DroneMap**. Ta jediná ikona dělá všechno:

- **nainstaluje** program, pokud ještě chybí (včetně vlastního Pythonu, nic dalšího nepotřebujete),
- **aktualizuje** ho, když je na GitHubu nová verze,
- **otevře** ho v prohlížeči. Bez internetu spustí verzi, kterou už máte.

První spuštění stáhne několik set MB, další už jen změny. Práva správce nejsou potřeba.

## Jak natočit video

| Nastavení | Doporučení |
| --- | --- |
| Kamera | kolmo dolů (−90°) po celý let |
| Video | 2,7K, 24–30 fps |
| Expozice | ručně zamknout, ať se jas během letu nemění |
| Titulky videa (Video Captions) | v aplikaci DJI Fly zapnout, ukládá se tím GPS |
| Dráha | rovné řady tam a zpět jako při sekání trávy |
| Světlo | zataženo nebo poledne, slabý vítr |

Sousední řady se musí překrývat aspoň z poloviny:

| Výška | Šířka záběru | Rozestup řad | Rychlost | Detail mapy ve 2,7K |
| --- | --- | --- | --- | --- |
| 50 m | 75 m | 30 m | do 6 m/s | 2,8 cm/px |
| 80 m | 120 m | 50 m | do 9 m/s | 4,4 cm/px |
| 110 m | 165 m | 70 m | do 12 m/s | 6,1 cm/px |

Vyšší let znamená méně řad a menší zkreslení domů a stromů. Nad 120 m se v otevřené kategorii létat nesmí. Kde létat můžete, ukazuje oficiální státní mapa [dronemap.gov.cz](https://dronemap.gov.cz) (s tímto programem má společné jen jméno).

## Jak udělat mapu

1. Zkopírujte video z karty do počítače. Pokud je vedle něj soubor `.SRT`, nechte ho ve stejné složce.
2. Najeďte v mapě zhruba na místo letu a zvolte **Přidat let**.
3. Vyberte video. Když dron záznam rozdělil na víc souborů, označte je všechny.
4. Ořízněte začátek a konec, kde kamera nemíří dolů, a zvolte **Vytvořit mapu**.

Další lety přidávejte stejně, na mapě se poskládají vedle sebe.

### Když video nemá GPS

Mini 2 SE ji neukládá vždy, záleží na firmwaru a zapnutých titulcích. Mapa vznikne i tak, jen ji umístíte sami:

1. Zadejte při přidání letu co nejpřesnější výšku, určuje velikost mapy.
2. **Upravit polohu**: přetáhněte mapu na místo, za roh ji natočte.
3. **Dorovnat podle satelitu**: program najde přesnou polohu sám. Stačí mu odhad do 50 metrů.

Nad holým polem nebo lesem nemusí být čeho se chytit. Program to v takovém případě oznámí a platí ruční poloha.

## Export

- **GeoTIFF** v plném rozlišení pro QGIS a další GIS programy
- **PNG** se souřadnicemi (world file)
- **Google Earth** (KMZ)

## Co čekat

- Mapa je složená z fotek kolmo dolů, není to 3D model. Vysoké budovy a stromy se na spojích mohou lámat.
- Voda, sníh a jednolité pole nemají body, podle kterých se snímky spojují.
- GPS dronu bývá o několik metrů vedle, proto se mapa na závěr dorovnává podle ortofota.
- Pětiminutové video ve Full HD trvalo při testu na 4 jádrech zhruba 2 minuty.

Hotové mapy a záznam chyb `dronemap.log` jsou v `%LOCALAPPDATA%\DroneMap\data`. Program odinstalujete smazáním složky `%LOCALAPPDATA%\DroneMap` a ikony; smažou se tím i hotové mapy.

## Podklady

Ortofoto © [ČÚZK](https://cuzk.gov.cz), satelitní snímky © Esri, Maxar, Earthstar Geographics, mapa a vyhledávání © přispěvatelé [OpenStreetMap](https://openstreetmap.org/copyright). Internet je potřeba jen pro ně, pro dorovnání a pro aktualizace.

## Pro vývoj

```bash
uv sync
uv run python -m dronemap
uv run pytest
```

| Soubor | Co dělá |
| --- | --- |
| `dronemap/telemetry.py` | GPS a výška z titulků DJI |
| `dronemap/mosaic.py` | výběr snímků, párování, společné vyrovnání |
| `dronemap/render.py` | dlaždice mapy |
| `dronemap/satellite.py` | dorovnání podle podkladu |
| `dronemap/server.py`, `dronemap/web/` | rozhraní (VoltinoLabs design system) |
| `windows/` | instalace a ikona |
| `tests/simulate.py` | simulovaný let pro testy |
