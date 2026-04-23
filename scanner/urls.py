from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('register/', views.register, name='register'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),
    path('dashboard/', views.book_list, name='book_list'),
    path('upload/', views.upload_book, name='upload_book'),
    path('process/', views.process_image, name='process_image'),
    path('edit-save/', views.edit_save_book, name='edit_save_book'),
    path('edit/<int:book_id>/', views.edit_book, name='edit_book'),
    path('delete/<int:book_id>/', views.delete_book, name='delete_book'),
]


# End of file
