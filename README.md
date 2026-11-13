# Endorse – fork pro upscale_m (Šárka Horská)

Zúžený fork [GeoMop/endorse](https://github.com/GeoMop/endorse), větev `RCS_elasticity`.
Obsahuje jen to, co potřebuje `apps/upscale_m` (homogenizace elasticity v rozpukaném prostředí):

- `apps/upscale_m/` – generování puklin a sítě, mikro/makro/DNS úlohy pro Flow123d, export do VTU
- `src/endorse/` – ta část knihovny endorse, kterou `upscale_m` importuje

Ostatní aplikace (chodby_inv, chodby_trans, tsx_inv), GUI, testy a nástroje knihovny jsou
v upstreamu. Potřebné změny od kolegů se stahují z remotu `upstream`:

    git fetch upstream
    git cherry-pick <commit>                        # konkrétní commit
    git checkout upstream/<větev> -- <soubor>       # konkrétní soubor

## Instalace

    python -m venv venv && source venv/bin/activate
    pip install -e .

Flow123d se spouští v Dockeru (obraz `flow123d/ci-gnu:4.0.3dev_9e91fe`, větev JS_constraints),
cesta ke spouštěči se nastavuje v `machine_config` konfigurace v `apps/upscale_m/configs/`.

## Licence

GPL 3.0, viz `LICENSE`. Původní autoři: tým projektu Endorse (TUL), viz upstream.
