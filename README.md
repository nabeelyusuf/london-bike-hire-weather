# What does a wet morning cost London's bike hire?

![Power BI dashboard for this project](dashboard.png)

See the [full write-up](https://nabeelyusufanalytics.shop/cycles/).

## The problem

When it rains in the morning rush, London's bike hire loses riders. How many, do they come back later, and are the bikes in the right place?

## Summary

**A wet working morning costs about 1,800 rides before 10am, a quarter of the usual number. The riders don't come back later in the day.** I joined a year of Santander Cycles hires, 9.1 million of them, to hourly weather.

## Three key findings

1. **A wet working morning costs about 1,800 rides before 10am**, a quarter of the usual number.
2. **The riders don't come back.** The rest of the day is 10% quieter too.
3. **Waterloo's busiest dock loses a net 205 bikes each weekday morning and has only 35 spaces**, so it runs out.

## Recommendation to management

Move bikes from the Bank area to Waterloo before 8am every weekday. Waterloo's busiest dock loses a net 205 bikes each morning and has only 35 spaces.

## Method

- `ingest.py` downloads the journey files one at a time, cleans them and keeps only the totals.
- `stations_flow.py` counts bikes arriving and leaving each dock in the morning.
- `analyze.py` compares wet mornings with dry ones in the same month, then runs a regression as a second check.

## How I checked it

- Two methods give nearly the same answer: 1,778 rides lost by comparing within the month, and 1,694 by regression.
- I checked the rest of the day. It was 10% quieter as well, so the trips were lost, not moved.

## Limits

- There were only 17 clearly wet working mornings, so the margin of error is wide.
- The weather is measured at one point in central London.

## Run it yourself

The daily totals are included, so the analysis runs straight away:

```
pip install -r requirements.txt
python analyze.py agg raw results tableau
```

To rebuild the totals from the journey files (a large download), run `ingest.py` and `stations_flow.py` first.

## Tools

Python (pandas, numpy), Power BI and Tableau. I used an AI assistant to help write the code; I chose the question, set the rules and checked the results.

## Data licence

Powered by TfL Open Data. Contains OS data © Crown copyright and database rights. Weather: [Open-Meteo](https://open-meteo.com/), CC BY 4.0.
