"""OPTIONAL (later): generation mix (rooftop / utility solar) from Open Electricity.

Needs an API key: put OPENELECTRICITY_API_KEY in .env (see .env.example), load it with
    from dotenv import load_dotenv; load_dotenv(); os.environ["OPENELECTRICITY_API_KEY"]

Docs:   https://docs.openelectricity.org.au
Limits: https://docs.openelectricity.org.au/api-reference/data-limits   (read before looping!)

Do this after the core pipeline works. Solar output mainly helps explain negative prices (RQ2).
Same pattern as weather.py: one function for the HTTP call, one pure function for parsing,
and a test for the parser using a small saved JSON example.
"""
