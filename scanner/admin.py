from django.contrib import admin
from .models import Book

@admin.register(Book)
class BookAdmin(admin.ModelAdmin):
    list_display = ('title', 'author', 'price', 'category', 'user', 'created_at')  # type: ignore
    list_filter = ('category', 'created_at', 'domain')
    search_fields = ('title', 'author', 'category')
