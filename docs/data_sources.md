# Where to get the data

This archive holds code and results only. The survey and democracy data belong
to the archives that publish them and are not redistributed here. All are free
for research use; some ask you to register or accept terms of use first.

These are the files used for all three volumes of the series.

| Data | Version | Download page | Permanent link | Used in |
|---|---|---|---|---|
| World Values Survey trend file, 1981–2022 | 4.1 | [worldvaluessurvey.org](https://www.worldvaluessurvey.org/WVSEVStrend.jsp) | [10.14281/18241.27](https://doi.org/10.14281/18241.27) | Volumes 1, 2, 3 |
| European Values Study trend file, 1981–2017 (ZA7503) | 3.0.0 | [GESIS](https://search.gesis.org/research_data/ZA7503) | [10.4232/1.14021](https://doi.org/10.4232/1.14021) | Volumes 1, 2, 3 |
| World Values Survey Wave 7 | 6.0 | [worldvaluessurvey.org](https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp) | [10.14281/18241.24](https://doi.org/10.14281/18241.24) | Volume 1 |
| Joint EVS/WVS, 2017–2022 | 5.0 | [worldvaluessurvey.org](https://www.worldvaluessurvey.org/WVSEVSjoint2017.jsp) | [10.14281/18241.26](https://doi.org/10.14281/18241.26) | Volume 1 (Figure 4.2) |
| V-Dem Country-Year: Full+Others | 14 | [V-Dem dataset archive](https://www.v-dem.net/data/dataset-archive/) | [10.23696/mcwt-fr58](https://doi.org/10.23696/mcwt-fr58) | Volumes 1, 2, 3 |
| Episodes of Regime Transformation (ERT) | 16 | [ert.csv on V-Dem's GitHub](https://github.com/vdeminstitute/ERT/blob/v16/inst/ert.csv) | [release v16](https://github.com/vdeminstitute/ERT/releases/tag/v16) | Volumes 1, 2, 3 |

Use these versions. V-Dem and ERT revise past years with each release, so newer
versions will not reproduce the books' numbers exactly.

## Which file to choose, and where to put it

**WVS trend file.** Choose the SPSS download, "WVS_Trend_1981_2022_v4.1 SPSS".
Save as `data/raw/wvs_trend/Trends_VS_1981_2022_Spss_v4_1.sav` (about 530 MB).

> Haerpfer, C., Inglehart, R., Moreno, A., Welzel, C., Kizilova, K., Diez-Medrano, J., Lagos, M., Norris, P., Ponarin, E., & Puranen, B. (Eds.). (2024). *World Values Survey (1981–2022): Trend file* (Version 4.1) [Data set]. JD Systems Institute & WVSA Secretariat. https://doi.org/10.14281/18241.27

**EVS trend file.** Choose the SPSS file `ZA7503_v3-0-0.sav` (about 220 MB).
Save in `data/raw/evs_trend/`. The file has a malformed metadata record that
stops most SPSS readers; `code/00_convert_spss.py` works around it.

> EVS. (2022). *EVS trend file 1981–2017* (ZA7503 data file, Version 3.0.0) [Data set]. GESIS Data Archive. https://doi.org/10.4232/1.14021

**WVS Wave 7.** Choose the CSV download, `WVS_Cross-National_Wave_7_csv_v6_0.csv`.
Save in `data/raw/wvs_wave7/`.

> Haerpfer, C., Inglehart, R., Moreno, A., Welzel, C., Kizilova, K., Diez-Medrano, J., Lagos, M., Norris, P., Ponarin, E., & Puranen, B. (Eds.). (2024). *World Values Survey: Round seven, country-pooled datafile* (Version 6.0.0) [Data set]. JD Systems Institute & WVSA Secretariat. https://doi.org/10.14281/18241.24

**Joint EVS/WVS.** The scripts here do not read this file. It is listed because
the book uses it for Figure 4.2.

> EVS/WVS. (2024). *Joint EVS/WVS 2017–2022 dataset (Joint EVS/WVS)* (Version 5.0.0) [Data set]. World Values Survey Association. https://doi.org/10.14281/18241.26

**V-Dem.** On the archive page, open version 14 and choose "Country-Year: V-Dem
Full+Others", CSV. Save as `data/raw/vdem_cy/V-Dem-CY-Full+Others-v14.csv`
(about 400 MB).

> Coppedge, M., Gerring, J., Knutsen, C. H., Lindberg, S. I., Teorell, J., Altman, D., . . . Ziblatt, D. (2024). *V-Dem dataset v14* [Data set]. Varieties of Democracy (V-Dem) Project, University of Gothenburg. https://doi.org/10.23696/mcwt-fr58

**ERT.** Save as `data/raw/vdem_ert/ert.csv`.

> Maerz, S. F., Edgell, A. B., Wilson, M. C., Hellmeier, S., & Lindberg, S. I. (2024). Episodes of regime transformation. *Journal of Peace Research, 61*(6), 967–984. https://doi.org/10.1177/00223433231168192

## Variable lists

`data/raw/codebooks/` lists the variables taken from the two trend files (names
and labels only). The full codebooks are on the download pages above.
