"""Service layer: business logic, callable from routes and workers alike.

Blueprints never talk to a third-party SDK directly — they go through a service
here, which normalises responses and raises one domain error per concern.
"""
